from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from agents import Challenger, MemoryRouter, MotifExtractor, Solver, Verifier
from memory import MemoryManager
from utils import (
    extract_question,
    extract_answer,
    extract_solution_answer,
    write_json,
)


@dataclass
class WorkflowConfig:
    """
    工作流配置数据类。
    """

    challenger_memory_path: Path
    solver_memory_path: Path
    seed_questions: List[str] = field(default_factory=list)
    summary_temperature: float = 0.2
    sample_total: int = 1
    sample_batch_size: int = 1
    challenger_top_k: int = 3
    solver_top_k: int = 3


class LinearWorkflow:
    """
    基于 Router-Challenger-Solver-Verifier-MotifExtractor 的线性闭环。
    """

    def __init__(self, config: WorkflowConfig):
        self.config = config
        base_dir = self.config.solver_memory_path.parent

        graph_dir = base_dir / "Graph"

        graph_dir.mkdir(parents=True, exist_ok=True)
        self.memory_manager = MemoryManager(graph_dir)
        self.router = MemoryRouter(self.memory_manager)
        self.rollout_path = base_dir / "Rollout.json"
        self.full_rollout_path = base_dir / "Full_Rollout.json"

        self.challenger = Challenger()
        self.solver = Solver()
        self.extractor = MotifExtractor(temperature=config.summary_temperature)
        self.verifier = Verifier()
        self.sample_total = max(1, config.sample_total)
        self.sample_batch_size = max(1, config.sample_batch_size)
        self.global_step = 0

    def run_once(self, seed_questions: List[str] | None = None) -> dict:
        """
        执行一次完整的闭环，返回各阶段结果。
        """
        active_seed_questions = seed_questions if seed_questions is not None else self.config.seed_questions
        seed_context = " ".join(active_seed_questions)
        challenger_memories = self.router.route_for_challenger(
            seed_context, top_k=self.config.challenger_top_k
        )

        step1_start = time.time()
        problem, gt, problem_candidates, problem_selected_idx, verifier_challenger_response = self._generate_problem(
            seed_context, challenger_memories, active_seed_questions
        )
        step1_end = time.time()

        print("【生成问题】")
        print(problem)
        print(gt)

        step2_start = time.time()
        solver_memories = self.router.route_for_solver(
            problem, top_k=self.config.solver_top_k
        )
        solution, answer, solution_candidates, solution_selected_idx, verifier_solver_response = self._generate_solution(
            problem, solver_memories
        )
        step2_end = time.time()

        print("【解答过程】")
        print(solution)

        self._save_rollout_entry(
            {
                "problem": problem,
                "gt": gt,
                "solution": solution,
                "answer": answer,
            }
        )
        self._save_full_rollout_entry(
            {
                "problems": [
                    {"id": f"problem_{idx}", "content": candidate}
                    for idx, candidate in enumerate(problem_candidates)
                ],
                "verifier_challenger_response": verifier_challenger_response,
                "problem_selected_idx": problem_selected_idx,
                "solutions": [
                    {"id": f"solution_{idx}", "content": candidate}
                    for idx, candidate in enumerate(solution_candidates)
                ],
                "verifier_solver_response": verifier_solver_response,
                "solution_selected_idx": solution_selected_idx,
                "final_problem": problem,
                "final_answer": answer,
            }
        )
        
        solver_rollout_text = f"Problem:\n{problem}\nSolution:\n{solution}"
        solver_theorems = self.extractor.extract_theorems(solver_rollout_text)[:2]
        solver_strategies = self.extractor.extract_strategies(solver_rollout_text, role="solver")[:2]
        solver_topology = self.extractor.infer_topology(solver_rollout_text, solver_theorems, solver_strategies)

        print("【记忆提取 - Solver Theorems】", [t.get("title", "") + ": " + t.get("content", "")[:50] for t in solver_theorems] if solver_theorems and isinstance(solver_theorems[0], dict) else solver_theorems)
        print("【记忆提取 - Solver Strategies】", [s.get("title", "") + ": " + s.get("content", "")[:50] for s in solver_strategies] if solver_strategies and isinstance(solver_strategies[0], dict) else solver_strategies)
        print("【记忆提取 - Solver Topology】", solver_topology)

        challenger_strategies = None
        challenger_topology = None
        if active_seed_questions:
            challenger_rollout_text = f"Seed Questions:\n{seed_context}\nGenerated Problem:\n{problem}"
            challenger_strategies = self.extractor.extract_strategies(challenger_rollout_text, role="challenger")[:2]
            challenger_topology = self.extractor.infer_topology(challenger_rollout_text, solver_theorems, challenger_strategies)

            print("【记忆提取 - Challenger Theorems】", [t.get("title", "") + ": " + t.get("content", "")[:50] for t in solver_theorems] if solver_theorems and isinstance(solver_theorems[0], dict) else solver_theorems)
            print("【记忆提取 - Challenger Strategies】", [s.get("title", "") + ": " + s.get("content", "")[:50] for s in challenger_strategies] if challenger_strategies and isinstance(challenger_strategies[0], dict) else challenger_strategies)
            print("【记忆提取 - Challenger Topology】", challenger_topology)

        self.memory_manager.add_rollout_result(
            question=problem,
            solution=answer,
            theorems=solver_theorems,
            solver_strategies=solver_strategies,
            solver_topology=solver_topology,
            challenger_strategies=challenger_strategies,
            challenger_topology=challenger_topology,
        )

        self.global_step += 1
        self._maybe_evolve()

        return {
            "problem": problem,
            "solution": solution,
            "solver_theorems": solver_theorems,
            "solver_strategies": solver_strategies,
            "solver_topology": solver_topology,
            "challenger_memories": challenger_memories,
            "solver_memories": solver_memories,
        }

    def run_dataset(
        self,
        seeds: List[dict],
        *,
        limit: int | None = None,
        start_index: int = 0,
    ) -> List[dict]:
        if not seeds:
            print("Seed dataset is empty, nothing to run.")
            return []

        results: List[dict] = []
        total = len(seeds)
        if start_index >= total:
            print(f"Start index {start_index} exceeds dataset size {total}, nothing to run.")
            return []
        max_rounds = limit if limit is not None else total - start_index
        if max_rounds is not None and max_rounds <= 0:
            print("Requested round limit is non-positive, nothing to run.")
            return []
        for idx in range(start_index, total):
            if max_rounds is not None and len(results) >= max_rounds:
                break

            entry = seeds[idx]
            question = entry.get("question")
            if not question:
                print(f"[Workflow] Seed entry #{idx} missing 'question', skipping.")
                continue

            print(f"\n==== Seed Round {len(results)+1} (dataset idx={idx}) ====")
            run_result = self.run_once([question])
            run_result["seed_entry"] = {
                "id": entry.get("id"),
                "source": entry.get("source"),
                "answer": entry.get("answer"),
                "question": question,
                "index": idx,
            }
            results.append(run_result)
        print(f"\nCompleted {len(results)} rounds out of requested {max_rounds}.")
        return results

    def run_evaluation(
        self,
        dataset: List[dict],
        *,
        result_dir: Path,
        limit: int | None = None,
        start_index: int = 0,
    ) -> List[dict]:
        if not dataset:
            print("Evaluation dataset is empty, nothing to run.")
            result_dir.mkdir(parents=True, exist_ok=True)
            write_json(result_dir / "eval_full.json", [])
            write_json(result_dir / "eval_summary.json", [])
            return []

        result_dir.mkdir(parents=True, exist_ok=True)
        detailed_path = result_dir / "eval_full.json"
        summary_path = result_dir / "eval_summary.json"

        detailed_records: List[dict] = []
        summary_records: List[dict] = []

        total = len(dataset)
        max_rounds = limit if limit is not None else None
        total_to_process = (
            min(max_rounds, total - start_index) if max_rounds is not None else total - start_index
        )
        if start_index >= total:
            print(f"Start index {start_index} exceeds dataset size {total}, nothing to evaluate.")
            write_json(detailed_path, [])
            write_json(summary_path, [])
            return []

        for idx in range(start_index, total):
            if max_rounds is not None and len(detailed_records) >= max_rounds:
                break

            entry = dataset[idx]
            problem = entry.get("question")
            gt = entry.get("answer")
            if not problem:
                print(f"[Eval] Entry #{idx} missing 'question', skipping.")
                continue

            solver_memories = self.router.route_for_solver(
                problem, top_k=self.config.solver_top_k
            )
            solution, extracted_answer, solution_candidates, selected_idx, verifier_solver_response = self._generate_solution(
                problem, solver_memories
            )
            selected_solution = (
                solution_candidates[selected_idx]
                if solution_candidates and 0 <= selected_idx < len(solution_candidates)
                else ""
            )
            solver_rollout_text = f"Problem:\n{problem}\nSolution:\n{selected_solution}"
            theorems = self.extractor.extract_theorems(solver_rollout_text)
            solver_theorems = theorems[0].get('description', "") if theorems else ""
            strategies = self.extractor.extract_strategies(solver_rollout_text, role="solver")
            solver_strategies = strategies[0].get('description', "") if strategies else ""
            solver_memories_rethink = self.router.route_for_solver_motif(
                solver_rollout_text, solver_theorems, solver_strategies, top_k=self.config.solver_top_k
            )
            answer_once = self.extract_last_boxed_content(selected_solution)
            solution_verify = self.solver.solve_verify(problem, answer_once, solver_memories_rethink)
            if "</think>" in solution_verify:
                solution_verify = solution_verify.split("</think>")[1].strip()
            answer_twice = self.extract_last_boxed_content(solution_verify)

            detailed_records.append(
                {
                    "problem": problem,
                    "gt": gt,
                    "metadata": {
                        key: value
                        for key, value in entry.items()
                        if key not in {"question", "answer"}
                    },
                    "solutions": [
                        {"id": f"solution_{cand_idx}", "content": candidate}
                        for cand_idx, candidate in enumerate(solution_candidates)
                    ],
                    "verifier_solver_response": verifier_solver_response,
                    "solution_selected_idx": selected_idx,
                    "selected_solution": selected_solution,
                    "final_solution": solution,
                    "extracted_answer": extracted_answer,
                    "final_solution_twice": solution_verify,
                    "extracted_answer_twice": answer_twice,
                }
            )

            summary_records.append(
                {
                    "problem": problem,
                    "gt": gt,
                    "selected_solution": selected_solution,
                    "extracted_answer": extracted_answer,
                    "final_solution_twice": solution_verify,
                    "extracted_answer_twice": answer_twice,
                }
            )

            write_json(detailed_path, detailed_records)
            write_json(summary_path, summary_records)
            print(
                f"[Eval] Completed entry {len(detailed_records)} / {total_to_process}"
            )

        print(f"Evaluation finished. Total {len(detailed_records)} entries processed.")
        return summary_records

    # ---- internal helpers ----
    def _save_rollout_entry(self, record: dict) -> None:
        data: List[dict]
        self.rollout_path.parent.mkdir(parents=True, exist_ok=True)
        if self.rollout_path.exists():
            try:
                with self.rollout_path.open("r", encoding="utf-8") as f:
                    existing = json.load(f)
                data = existing if isinstance(existing, list) else []
            except json.JSONDecodeError:
                data = []
        else:
            data = []

        data.append(record)
        with self.rollout_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _generate_problem(
        self,
        seed_context: str,
        challenger_memories: List[dict],
        seed_questions: List[str],
    ) -> tuple[str, str, List[str], int]:
        while True:
            if self.sample_total == 1:
                candidates = [self.challenger.generate_question(seed_questions, challenger_memories)]
            else:
                candidates = self.challenger.generate_questions(
                    seed_questions,
                    challenger_memories,
                    sample_total=self.sample_total,
                    sample_batch_size=self.sample_batch_size,
                )
            candidates = self.extract_post_think_content(candidates)
            valid_candidates = [
                candidate for candidate in candidates if extract_question(candidate) and extract_answer(candidate)
            ]
            if not valid_candidates:
                print("Problem generation invalid, retrying...")
                continue
            if self.sample_total > 1 and len(valid_candidates) > 1:
                task_description = (
                    "Select the best newly generated math problem. "
                    "Prefer statements that are well-posed, original, and include a clear boxed final answer.\n"
                    f"Seed Context:\n{seed_context}"
                )
                selected_idx, verifier_response = self.verifier.select_best(task_description, valid_candidates)
                chosen = valid_candidates[selected_idx]
            else:
                chosen = valid_candidates[0]
                selected_idx = 0
            problem = extract_question(chosen)
            gt = extract_answer(chosen)
            if problem and gt:
                return problem, gt, valid_candidates, selected_idx, verifier_response
            print("Verifier-selected problem invalid, retrying...")

    def _generate_solution(
        self, problem: str, solver_memories: List[dict]
    ) -> tuple[str, str, List[str], int]:
        while True:
            if self.sample_total == 1:
                candidates = [self.solver.solve(problem, solver_memories)]
            else:
                candidates = self.solver.solve_batch(
                    problem,
                    solver_memories,
                    sample_total=self.sample_total,
                    sample_batch_size=self.sample_batch_size,
                )
            candidates = self.extract_post_think_content(candidates)
            valid_candidates = [candidate for candidate in candidates if extract_solution_answer(candidate)]
            if not valid_candidates:
                print("Solution generation invalid, retrying...")
                continue
            if self.sample_total > 1 and len(valid_candidates) > 1:
                task_description = (
                    "Select the best full reasoning trajectory that solves the given problem. "
                    "Ensure the reasoning is correct, detailed, and the final answer in boxed{} matches the derivation.\n"
                    f"Problem:\n{problem}"
                )
                selected_idx, verifier_response = self.verifier.select_best(task_description, valid_candidates)
                chosen = valid_candidates[selected_idx]
            else:
                chosen = valid_candidates[0]
                selected_idx = 0
                verifier_response = ""
            answer = extract_solution_answer(chosen)
            if answer:
                reasoning = chosen
                solution = f"Reasoning:{reasoning}\nAnswer:{answer}"
                return solution, answer, valid_candidates, selected_idx, verifier_response
            print("Verifier-selected solution invalid, retrying...")

    def extract_post_think_content(self, candidates: list[str]) -> list[str]:
        processed_candidates = []
        for item in candidates:
            if "</think>" in item:
                content = item.split("</think>", 1)[1]
                processed_candidates.append(content.strip())
            else:
                processed_candidates.append(item.strip())
        return processed_candidates

    def _save_full_rollout_entry(self, record: dict) -> None:
        data: List[dict]
        self.full_rollout_path.parent.mkdir(parents=True, exist_ok=True)
        if self.full_rollout_path.exists():
            try:
                with self.full_rollout_path.open("r", encoding="utf-8") as f:
                    existing = json.load(f)
                data = existing if isinstance(existing, list) else []
            except json.JSONDecodeError:
                data = []
        else:
            data = []

        data.append(record)
        with self.full_rollout_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _maybe_evolve(self) -> None:
        if self.global_step <= 0 or self.global_step % 10 != 0:
            return
        # print("[Evolution] merging similar motifs...")
        # self.memory_manager.merge_similar(threshold=0.9)
        print("[Evolution] sharing strategy...")

        def _transform(title: str, category: str, content: str, target_role: str) -> dict | None:
            return self.extractor.transform_strategy(title, category, content, target_role)

        self.memory_manager.share_strategy(_transform)
    
    def extract_last_boxed_content(self, text: str) -> str:
        """
        提取字符串中最后一个 \boxed{} 中的内容。
        通过括号计数算法处理嵌套结构，避免正则贪婪匹配问题。
        """
        marker = "oxed{"
        
        start_index = text.rfind(marker)
        
        if start_index == -1:
            return None
        
        content_start_index = start_index + len(marker)
        
        balance = 1
        current_index = content_start_index
        text_length = len(text)
        
        while current_index < text_length:
            char = text[current_index]
            
            if char == '{':
                balance += 1
            elif char == '}':
                balance -= 1
            
            if balance == 0:
                return text[content_start_index:current_index]
            
            current_index += 1
            
        return ""

