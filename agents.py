from __future__ import annotations

import json
import re
from typing import List, Sequence

from embedding_client import embeddings_available, get_text_embedding
from memory import MemoryManager
from prompts import (
    CHALLENGER_PROMPT,
    SOLVER_PROMPT,
    CHALLENGER_SYSTEM_PROMPT,
    SOLVER_SYSTEM_PROMPT,
    SUMMARIZER_PROMPT,
    SUMMARIZER_SYSTEM_PROMPT,
    SUMMARIZER_CHALLENGER_PROMPT,
    SUMMARIZER_CHALLENGER_SYSTEM_PROMPT,
    THEOREM_EXTRACTOR_PROMPT,
    THEOREM_EXTRACTOR_SYSTEM_PROMPT,
    VERIFIER_PROMPT,
    VERIFIER_SYSTEM_PROMPT,
    STRATEGY_TRANSFORM_SOLVER_SYSTEM_PROMPT,
    STRATEGY_TRANSFORM_SOLVER_PROMPT,
    STRATEGY_TRANSFORM_CHALLENGER_SYSTEM_PROMPT,
    STRATEGY_TRANSFORM_CHALLENGER_PROMPT,
    SOLVER_PROMPT_REFLECTION
)
from utils import format_memories, generate_text, generate_text_batch


class BaseAgent:
    """
    提供统一的生成接口。
    """

    role: str = "agent"

    def __init__(
        self,
        max_new_tokens: int = 32768,
        temperature: float = 0.6,
        system_prompt: str | None = None,
        enable_thinking: bool = True,
    ):
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.system_prompt = system_prompt
        self.enable_thinking = enable_thinking

    def run(self, prompt: str) -> str:
        return generate_text(
            prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            system_prompt=self.system_prompt,
            enable_thinking=self.enable_thinking,
        )

    def run_batch(
        self,
        prompts: Sequence[str],
        *,
        system_prompts: Sequence[str | None] | str | None = None,
        batch_size: int | None = None,
    ) -> List[str]:
        return generate_text_batch(
            prompts,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            system_prompts=system_prompts,
            batch_size=batch_size,
            enable_thinking=self.enable_thinking,
        )


class Challenger(BaseAgent):
    """
    负责提出新问题的智能体。
    """

    role = "challenger"

    def generate_question(self, seed_questions: List[str], memories: List[dict]) -> str:
        memory_block = format_memories(memories)
        prompt = CHALLENGER_PROMPT
        self.system_prompt = CHALLENGER_SYSTEM_PROMPT.format(
            seed_questions="\n".join(f"- {q}" for q in seed_questions) or "（No Seed Questions）",
            retrieved_memories=memory_block,
        )
        return self.run(prompt)

    def generate_questions(
        self,
        seed_questions: List[str],
        memories: List[dict],
        sample_total: int,
        sample_batch_size: int | None = None,
    ) -> List[str]:
        memory_block = format_memories(memories)
        self.system_prompt = CHALLENGER_SYSTEM_PROMPT.format(
            seed_questions="\n".join(f"- {q}" for q in seed_questions) or "（No Seed Questions）",
            retrieved_memories=memory_block,
        )
        prompt = CHALLENGER_PROMPT
        # print(self.system_prompt)
        # print(prompt)
        # exit()
        prompts = [prompt] * max(1, sample_total)
        system_prompts = [self.system_prompt] * len(prompts)
        return self.run_batch(prompts, system_prompts=system_prompts, batch_size=sample_batch_size)


class Solver(BaseAgent):
    """
    负责解题的智能体。
    """

    role = "solver"

    def solve(self, problem: str, memories: List[dict]) -> str:
        memory_block = format_memories(memories)
        self.system_prompt = SOLVER_SYSTEM_PROMPT.format(retrieved_memories=memory_block)
        prompt = SOLVER_PROMPT.format(problem=problem)
        return self.run(prompt)
    
    def solve_verify(self, problem: str, answer: str, memories: List[dict]) -> str:
        memory_block = format_memories(memories)
        self.system_prompt = SOLVER_SYSTEM_PROMPT.format(retrieved_memories=memory_block)
        prompt = SOLVER_PROMPT_REFLECTION.format(problem=problem, previous_answer=answer)
        return self.run(prompt)

    def solve_batch(
        self,
        problem: str,
        memories: List[dict],
        sample_total: int,
        sample_batch_size: int | None = None,
    ) -> List[str]:
        memory_block = format_memories(memories)
        self.system_prompt = SOLVER_SYSTEM_PROMPT.format(retrieved_memories=memory_block)
        prompt = SOLVER_PROMPT.format(problem=problem)
        prompts = [prompt] * max(1, sample_total)
        system_prompts = [self.system_prompt] * len(prompts)
        return self.run_batch(prompts, system_prompts=system_prompts, batch_size=sample_batch_size)


class Summarizer(BaseAgent):
    """
    将一次问答提炼为策略经验。
    """

    role = "summarizer"

    def __init__(
        self,
        max_new_tokens: int = 32678,
        temperature: float = 0.2,
        system_prompt: str | None = SUMMARIZER_SYSTEM_PROMPT,
        enable_thinking: bool = True,
    ):
        super().__init__(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            system_prompt=system_prompt,
            enable_thinking=enable_thinking,
        )

    def summarize(self, problem: str, solution: str, role: str) -> List[dict]:
        if role == "challenger":
            self.system_prompt = SUMMARIZER_CHALLENGER_SYSTEM_PROMPT
            prompt = SUMMARIZER_CHALLENGER_PROMPT.format(problem=problem, solution=solution)
        else:
            self.system_prompt = SUMMARIZER_SYSTEM_PROMPT
            prompt = SUMMARIZER_PROMPT.format(problem=problem, solution=solution)
        raw_output = self.run(prompt)
        data = []
        try:
            # 1. 根据 "# Memory Item" (后面可能跟数字) 将输出切分为多个片段
            item_chunks = re.split(r'# Memory Item\s*\d*', raw_output)
            
            for chunk in item_chunks:
                chunk = chunk.strip()
                if not chunk:
                    continue
                    
                # 2. 针对每个片段，使用正则提取 Title, Description, Content
                title_match = re.search(r'## Title\s*(.*?)(?:\n|$)', chunk)
                desc_match = re.search(r'## Description\s*(.*?)(?:\n|$)', chunk)
                content_match = re.search(r'## Content\s*(.*)', chunk, re.DOTALL)
                
                # 只有当三个字段都找到时才视为有效数据
                if title_match and desc_match and content_match:
                    raw_content = content_match.group(1).strip()
                    clean_content = re.sub(r'\s*```+\s*$', '', raw_content).strip()
                    entry = {
                        "title": title_match.group(1).strip(),
                        "description": desc_match.group(1).strip(),
                        "content": clean_content
                    }
                    data.append(entry)
            return data

        except Exception as e:
            print(f"Error parsing memory items: {e}")
            return []


class TheoremExtractor(BaseAgent):
    """
    从解答中提取定理、引理或数学原理。
    """

    role = "theorem_extractor"

    def __init__(
        self,
        max_new_tokens: int = 32678,
        temperature: float = 0.2,
        system_prompt: str | None = THEOREM_EXTRACTOR_SYSTEM_PROMPT,
        enable_thinking: bool = True,
    ):
        super().__init__(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            system_prompt=system_prompt,
            enable_thinking=enable_thinking,
        )

    def extract(self, problem: str, solution: str) -> List[dict]:
        """
        提取定理，返回格式与 Summarizer.summarize() 相同。
        """
        self.system_prompt = THEOREM_EXTRACTOR_SYSTEM_PROMPT
        prompt = THEOREM_EXTRACTOR_PROMPT.format(problem=problem, solution=solution)
        raw_output = self.run(prompt)
        data = []
        try:
            # 1. 根据 "# Memory Item" (后面可能跟数字) 将输出切分为多个片段
            item_chunks = re.split(r'# Memory Item\s*\d*', raw_output)
            
            for chunk in item_chunks:
                chunk = chunk.strip()
                if not chunk:
                    continue
                    
                # 2. 针对每个片段，使用正则提取 Title, Description, Content
                title_match = re.search(r'## Title\s*(.*?)(?:\n|$)', chunk)
                desc_match = re.search(r'## Description\s*(.*?)(?:\n|$)', chunk)
                content_match = re.search(r'## Content\s*(.*)', chunk, re.DOTALL)
                
                # 只有当三个字段都找到时才视为有效数据
                if title_match and desc_match and content_match:
                    raw_content = content_match.group(1).strip()
                    clean_content = re.sub(r'\s*```+\s*$', '', raw_content).strip()
                    entry = {
                        "title": title_match.group(1).strip(),
                        "description": desc_match.group(1).strip(),
                        "content": clean_content
                    }
                    data.append(entry)
            return data

        except Exception as e:
            print(f"Error parsing theorem items: {e}")
            return []


class MotifExtractor(BaseAgent):
    """
    Multi-stage motif extraction pipeline: theorems -> strategies -> topology.
    """

    role = "motif_extractor"

    TOPOLOGY_PROMPT = """
You are a logician. We already extracted these theorems and strategies.
Theorems:
{theorems}
Strategies:
{strategies}

Question: Do any theorems provide strong logical support for any strategies?
Output ONLY a JSON array of index pairs [[t_idx, s_idx], ...]. Return [] if none.
"""

    SHARE_PROMPT = """
You are a translator between roles.
Given a strategy, rewrite it as a constraint that a {target_role} could use to craft a new problem.
Return only the transformed strategy text.
Source strategy:
{strategy}
"""

    def __init__(self, max_new_tokens: int = 2048, temperature: float = 0.3):
        super().__init__(max_new_tokens=max_new_tokens, temperature=temperature)
        # Use Summarizer for strategy extraction
        self.summarizer = Summarizer(temperature=temperature)
        # Use TheoremExtractor for theorem extraction
        self.theorem_extractor = TheoremExtractor(temperature=temperature)

    def extract_theorems(self, rollout_text: str) -> List[str]:
        """
        Extract theorems using the TheoremExtractor class.
        Parse rollout_text to extract problem and solution, then call TheoremExtractor.extract().
        """
        # Parse rollout_text to extract problem and solution
        problem = ""
        solution = ""
        
        if "Problem:\n" in rollout_text and "Solution:\n" in rollout_text:
            # Solver format: "Problem:\n{problem}\nSolution:\n{solution}"
            parts = rollout_text.split("Solution:\n", 1)
            problem = parts[0].replace("Problem:\n", "").strip()
            solution = parts[1].strip() if len(parts) > 1 else ""
        elif "Seed Questions:\n" in rollout_text and "Generated Problem:\n" in rollout_text:
            # Challenger format: "Seed Questions:\n{seed}\nGenerated Problem:\n{problem}"
            # For challenger, the seed questions are the "problem" and the generated problem is the "solution"
            parts = rollout_text.split("Generated Problem:\n", 1)
            problem = parts[0].replace("Seed Questions:\n", "").strip()
            solution = parts[1].strip() if len(parts) > 1 else ""
        else:
            # Fallback: try to extract from the text
            lines = rollout_text.split("\n")
            problem = "\n".join(lines[:len(lines)//2]) if lines else ""
            solution = "\n".join(lines[len(lines)//2:]) if lines else ""
        
        # Use TheoremExtractor to extract theorems (returns List[dict] with title, description, content)
        theorem_items = self.theorem_extractor.extract(problem, solution)
        
        # Return full dict items instead of just content strings
        return theorem_items

    def extract_strategies(self, rollout_text: str, role: str) -> List[str]:
        """
        Extract strategies using the original Summarizer class.
        Parse rollout_text to extract problem and solution, then call Summarizer.summarize().
        """
        # Parse rollout_text to extract problem and solution
        problem = ""
        solution = ""
        
        if "Problem:\n" in rollout_text and "Solution:\n" in rollout_text:
            # Solver format: "Problem:\n{problem}\nSolution:\n{solution}"
            parts = rollout_text.split("Solution:\n", 1)
            problem = parts[0].replace("Problem:\n", "").strip()
            solution = parts[1].strip() if len(parts) > 1 else ""
        elif "Seed Questions:\n" in rollout_text and "Generated Problem:\n" in rollout_text:
            # Challenger format: "Seed Questions:\n{seed}\nGenerated Problem:\n{problem}"
            # For challenger, the seed questions are the "problem" and the generated problem is the "solution"
            parts = rollout_text.split("Generated Problem:\n", 1)
            problem = parts[0].replace("Seed Questions:\n", "").strip()
            solution = parts[1].strip() if len(parts) > 1 else ""
        else:
            # Fallback: try to extract from the text
            lines = rollout_text.split("\n")
            problem = "\n".join(lines[:len(lines)//2]) if lines else ""
            solution = "\n".join(lines[len(lines)//2:]) if lines else ""
        
        # Use Summarizer to extract strategies (returns List[dict] with title, description, content)
        memory_items = self.summarizer.summarize(problem, solution, role)
        
        # Return full dict items instead of just content strings
        return memory_items

    def infer_topology(self, rollout_text: str, theorems: List[dict | str], strategies: List[dict | str]) -> List[List[int]]:
        # Convert dict items to strings for display in prompt
        theorem_strs = []
        for idx, t in enumerate(theorems):
            if isinstance(t, dict):
                theorem_strs.append(f"[{idx}] {t.get('title', '')}: {t.get('content', '')}")
            else:
                theorem_strs.append(f"[{idx}] {t}")
        
        strategy_strs = []
        for idx, s in enumerate(strategies):
            if isinstance(s, dict):
                strategy_strs.append(f"[{idx}] {s.get('title', '')}: {s.get('content', '')}")
            else:
                strategy_strs.append(f"[{idx}] {s}")
        
        prompt = self.TOPOLOGY_PROMPT.format(
            # rollout=rollout_text,
            theorems="\n".join(theorem_strs) or "None",
            strategies="\n".join(strategy_strs) or "None",
        )
        raw = self.run(prompt)
        if "</think>" in raw:
            raw = raw.split("</think>")[1].strip()
        try:
            pairs = json.loads(raw)
            if isinstance(pairs, list):
                cleaned = []
                for pair in pairs:
                    if isinstance(pair, list) and len(pair) == 2 and all(isinstance(x, int) for x in pair):
                        cleaned.append(pair)
                return cleaned
        except Exception as exc:
            print(f"[MotifExtractor] topology parse failed: {exc}")
        return []

    def transform_strategy(self, title: str, category: str, content: str, target_role: str) -> dict | None:
        """
        Transform a strategy from one role to another.
        Returns a dict with 'title', 'description' (used as category), and 'content', or None if parsing fails.
        """
        if target_role == "solver":
            self.system_prompt = STRATEGY_TRANSFORM_SOLVER_SYSTEM_PROMPT
            prompt = STRATEGY_TRANSFORM_SOLVER_PROMPT.format(
                title=title,
                category=category,
                content=content
            )
        else:  # challenger
            self.system_prompt = STRATEGY_TRANSFORM_CHALLENGER_SYSTEM_PROMPT
            prompt = STRATEGY_TRANSFORM_CHALLENGER_PROMPT.format(
                title=title,
                category=category,
                content=content
            )
        
        raw_output = self.run(prompt)
        
        try:
            # Parse markdown output similar to Summarizer.summarize()
            # 1. 根据 "# Memory Item" (后面可能跟数字) 将输出切分为多个片段
            item_chunks = re.split(r'# Memory Item\s*\d*', raw_output)
            
            for chunk in item_chunks:
                chunk = chunk.strip()
                if not chunk:
                    continue
                    
                # 2. 针对每个片段，使用正则提取 Title, Description, Content
                title_match = re.search(r'## Title\s*(.*?)(?:\n|$)', chunk)
                desc_match = re.search(r'## Description\s*(.*?)(?:\n|$)', chunk)
                content_match = re.search(r'## Content\s*(.*)', chunk, re.DOTALL)
                
                # 只有当三个字段都找到时才视为有效数据
                if title_match and desc_match and content_match:
                    raw_content = content_match.group(1).strip()
                    clean_content = re.sub(r'\s*```+\s*$', '', raw_content).strip()
                    return {
                        "title": title_match.group(1).strip(),
                        "description": desc_match.group(1).strip(),  # This will be used as category
                        "content": clean_content
                    }
            # 如果没有找到有效数据，返回 None
            return None

        except Exception as e:
            print(f"Error parsing transformed strategy: {e}")
            return None


class MemoryRouter:
    """
    简单路由器，根据请求从指定记忆库检索上下文。
    """

    def __init__(self, memory_manager: MemoryManager):
        self.memory_manager = memory_manager

    def route_for_challenger(self, seed_context: str, top_k: int = 1) -> List[dict]:
        return self.memory_manager.retrieve_motifs(seed_context, role="challenger", top_k=top_k)

    def route_for_solver(self, problem: str, top_k: int = 1) -> List[dict]:
        return self.memory_manager.retrieve_motifs(problem, role="solver", top_k=top_k)
    
    def route_for_solver_motif(self, problem: str, theorem: str, strategy: str, top_k: int = 1) -> List[dict]:
        return self.memory_manager.retrieve_motifs_qts(problem, theorem, strategy, role="solver", top_k=top_k)


class Verifier(BaseAgent):
    """
    负责在并行采样结果中挑选最佳候选。
    """

    role = "verifier"

    def __init__(self, max_new_tokens: int = 128, temperature: float = 0.1):
        super().__init__(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            system_prompt=VERIFIER_SYSTEM_PROMPT,
            enable_thinking=False,
        )

    def select_best(self, task_description: str, candidates: List[str]) -> int:
        if not candidates:
            return 0
        candidate_block = "\n\n".join(f"[{idx}]\n{candidate}" for idx, candidate in enumerate(candidates))
        prompt = VERIFIER_PROMPT.format(task_description=task_description, candidates=candidate_block)
        response = self.run(prompt)
        match = re.search(r"BEST_INDEX\s*:\s*(\d+)", response)
        if match:
            idx = int(match.group(1))
            if 0 <= idx < len(candidates):
                return idx, response
        return 0, response

