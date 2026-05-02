"""
Motif-driven relational memory store backed by JSON files.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from embedding_client import (
    cosine_similarity,
    embeddings_available,
    get_text_embedding,
)
from utils import (
    ensure_json_file,
    format_memories,
    read_json,
    simple_similarity,
    write_json,
)


@dataclass
class FactRecord:
    id: str
    question: str
    solution: str
    embedding: List[float]
    related_motif_ids: List[str]


@dataclass
class TheoremRecord:
    id: str
    title: str
    content: str
    category: str
    category_embedding: List[float]


@dataclass
class StrategyRecord:
    id: str
    title: str
    content: str
    category: str
    category_embedding: List[float]
    role: str  # "challenger" or "solver"


@dataclass
class MotifRecord:
    id: str
    fact_id: str
    theorem_ids: List[str]
    strategy_ids: List[str]
    role: str
    # summary_embedding is a 3-component list: [fact_embed, support1_embed, support2_embed]
    # Each component is a separate embedding vector (no pooling).
    summary_embedding: List[List[float]]


class MemoryManager:
    """
    Central manager for motif-driven relational JSON storage.
    """

    def __init__(
        self,
        base_dir: Path,
        *,
        component_weights: Sequence[float] | None = None,
    ):
        """
        Initialize MemoryManager with base directory (typically Graph folder).
        All JSON files (fact.json, theorem.json, strategy.json, motifs.json) will be saved here.
        """
        self.base_dir = base_dir
        self.fact_path = self.base_dir / "fact.json"
        self.theorem_path = self.base_dir / "theorem.json"
        self.strategy_path = self.base_dir / "strategy.json"
        self.motif_path = self.base_dir / "motifs.json"
        for path in [self.fact_path, self.theorem_path, self.strategy_path, self.motif_path]:
            ensure_json_file(path, [])
        # Weights for component-wise retrieval: w0 * fact + w1 * first support + w2 * second support
        if component_weights is None:
            self.component_weights = (1.0, 1.0, 1.0)
        else:
            # Ensure exactly 3 floats
            w = list(component_weights)[:3]
            while len(w) < 3:
                w.append(0.0)
            self.component_weights = tuple(float(x) for x in w)

    # ---- basic IO helpers ----
    def _load(self, path: Path) -> List[dict]:
        return list(read_json(path))

    def _save(self, path: Path, data: Sequence[dict]) -> None:
        write_json(path, list(data))

    # ---- retrieval ----
    def retrieve_motifs(self, query: str, role: str, top_k: int = 3) -> List[dict]:
        """
        Retrieve motifs from motifs.json file based on query and role.
        This is the primary retrieval mechanism - all retrieval goes through motifs.json.
        """
        motifs = self._load(self.motif_path)  # Load from motifs.json
        if not motifs:
            return []

        q_embed: List[float] = []
        if embeddings_available() and query:
            try:
                q_embed = get_text_embedding(query)
            except Exception as exc:
                print(f"[MemoryManager] query embedding failed: {exc}")

        scored: List[tuple[float, dict]] = []
        for motif in motifs:
            if role and motif.get("role") and motif.get("role") != role:
                continue
            m_embed = motif.get("summary_embedding")
            if q_embed and m_embed:
                # Support both new 3-component format and legacy flat vector format.
                if isinstance(m_embed, list) and m_embed and isinstance(m_embed[0], list):
                    # New format: [[fact_vec], [support1_vec], [support2_vec]]
                    score = self._weighted_motif_score(q_embed, m_embed)
                else:
                    # Legacy format: single pooled vector
                    score = cosine_similarity(q_embed, m_embed)
            else:
                score = simple_similarity(self._motif_text(motif), query)
            scored.append((score, motif))

        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = [item for score, item in scored[:top_k] if score > 0]
        return [{"title": f"Motif {m.get('id')}", "content": self._motif_text(m)} for m in chosen]

    # ---- retrieval ----
    def retrieve_motifs_qts(self, problem: str, theorem: str, strategy: str, role: str, top_k: int = 3) -> List[dict]:
        """
        Retrieve motifs based on the triplet structure of (Problem, Theorem, Strategy).
        """
        motifs = self._load(self.motif_path)  # Load from motifs.json
        if not motifs:
            return []

        q_embed: List[List[float]] = [] # 类型变为嵌套列表
        
        # 1. 分别生成三个部分的向量，组成查询三元组
        if embeddings_available():
            try:
                # 定义一个内部辅助函数来处理空字符串的情况
                # 如果某部分(如theorem)为空，则返回空列表或None，避免Embedding报错
                def _safe_get_embed(text):
                    return get_text_embedding(text) if text and text.strip() else []

                p_embed = _safe_get_embed(problem)
                t_embed = _safe_get_embed(theorem)
                s_embed = _safe_get_embed(strategy)
                
                # 只有当核心的 problem 有向量时，我们才认为向量化成功
                if p_embed:
                    # 组成 [Problem向量, Theorem向量, Strategy向量] 的结构
                    q_embed = [p_embed, t_embed, s_embed]
                    
            except Exception as exc:
                print(f"[MemoryManager] QTS embedding failed: {exc}")

        scored: List[tuple[float, dict]] = []
        for motif in motifs:
            if role and motif.get("role") and motif.get("role") != role:
                continue
            
            m_embed = motif.get("summary_embedding")
            
            if q_embed and m_embed:
                if isinstance(m_embed, list) and len(m_embed) > 0 and isinstance(m_embed[0], list):
                    score = self._weighted_motif_score_triple(q_embed, m_embed)

                else:
                    score = cosine_similarity(q_embed[0], m_embed)
            else:
                score = simple_similarity(self._motif_text(motif), problem)
            
            strategy_num = len(motif.get("strategy_ids"))
            theorem_num = len(motif.get("theorem_ids"))
            if strategy_num == 1 and theorem_num == 1:
                score = score + 0.5
            
            scored.append((score, motif))

        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = [item for score, item in scored[:top_k] if score > 0]
        return [{"title": f"Motif {m.get('id')}", "content": self._motif_text(m)} for m in chosen]

    def add_rollout_result(
        self,
        question: str,
        solution: str,
        theorems: Iterable[dict | str],  # Can be List[dict] with title/description/content or List[str]
        solver_strategies: Iterable[dict | str] | None = None,  # Solver strategies
        solver_topology: Iterable[Sequence[int]] | None = None,  # Solver topology
        challenger_strategies: Iterable[dict | str] | None = None,  # Challenger strategies
        challenger_topology: Iterable[Sequence[int]] | None = None,  # Challenger topology
    ) -> None:
        fact_records = self._load(self.fact_path)
        theorem_records = self._load(self.theorem_path)
        strategy_records = self._load(self.strategy_path)
        motif_records = self._load(self.motif_path)

        fact_id = str(uuid.uuid4())
        fact_embed = self._maybe_embed(question)
        fact_record_dict = {
            "id": fact_id,
            "question": question,
            "solution": solution,
            "embedding": fact_embed,
            "related_motif_ids": [],
        }
        fact_records.append(fact_record_dict)

        theorem_ids: List[str] = []
        for th in theorems:
            t_id = str(uuid.uuid4())
            theorem_ids.append(t_id)
            
            if isinstance(th, dict):
                title = th.get("title", "").strip()
                content = th.get("content", "").strip()
                category = th.get("description", "").strip()
            else:
                title = ""
                content = str(th).strip()
                category = ""
            
            category_embedding = self._maybe_embed(category) if category else []
            
            theorem_records.append(
                TheoremRecord(
                    id=t_id,
                    title=title,
                    content=content,
                    category=category,
                    category_embedding=category_embedding,
                ).__dict__
            )

        # Save strategies separately for solver and challenger
        solver_strategy_ids: List[str] = []
        challenger_strategy_ids: List[str] = []
        
        if solver_strategies:
            for st in solver_strategies:
                s_id = str(uuid.uuid4())
                solver_strategy_ids.append(s_id)
                
                # Handle both dict format and string format
                if isinstance(st, dict):
                    title = st.get("title", "").strip()
                    content = st.get("content", "").strip()
                    category = st.get("description", "").strip()
                else:
                    title = ""
                    content = str(st).strip()
                    category = ""
                
                category_embedding = self._maybe_embed(category) if category else []
                
                strategy_records.append(
                    StrategyRecord(
                        id=s_id,
                        title=title,
                        content=content,
                        category=category,
                        category_embedding=category_embedding,
                        role="solver",
                    ).__dict__
                )
        
        if challenger_strategies:
            for st in challenger_strategies:
                s_id = str(uuid.uuid4())
                challenger_strategy_ids.append(s_id)
                
                # Handle both dict format and string format
                if isinstance(st, dict):
                    title = st.get("title", "").strip()
                    content = st.get("content", "").strip()
                    category = st.get("description", "").strip()
                else:
                    title = ""
                    content = str(st).strip()
                    category = ""
                
                category_embedding = self._maybe_embed(category) if category else []
                
                strategy_records.append(
                    StrategyRecord(
                        id=s_id,
                        title=title,
                        content=content,
                        category=category,
                        category_embedding=category_embedding,
                        role="challenger",
                    ).__dict__
                )

        theorem_map = {t["id"]: t for t in theorem_records}
        strategy_map = {s["id"]: s for s in strategy_records}
        new_motifs: List[MotifRecord] = []

        # Motif 1: Q + 所有 Theorems (只生成一次，不区分role)
        if theorem_ids:
            new_motifs.append(
                self._build_motif(
                    fact_id=fact_id,
                    theorem_ids=theorem_ids,  # 所有 theorems
                    strategy_ids=[],
                    role="solver",  # 使用 solver 作为默认 role，因为 theorems 是共用的
                    fact_embedding=fact_embed,
                    theorem_map=theorem_map,
                    strategy_map={},
                )
            )
        
        # Motif 2: Q + 所有 Solver Strategies
        if solver_strategy_ids:
            new_motifs.append(
                self._build_motif(
                    fact_id=fact_id,
                    theorem_ids=[],
                    strategy_ids=solver_strategy_ids,  # 所有 solver strategies
                    role="solver",
                    fact_embedding=fact_embed,
                    theorem_map={},
                    strategy_map=strategy_map,
                )
            )
        
        # Motif 3: Q + 所有 Challenger Strategies
        if challenger_strategy_ids:
            new_motifs.append(
                self._build_motif(
                    fact_id=fact_id,
                    theorem_ids=[],
                    strategy_ids=challenger_strategy_ids,  # 所有 challenger strategies
                    role="challenger",
                    fact_embedding=fact_embed,
                    theorem_map={},
                    strategy_map=strategy_map,
                )
            )
        
        # Type C: Topology-based motifs - Solver role
        # 根据 solver_topology 生成单个 T + 单个 S 的配对 motif
        if solver_topology and solver_strategies:
            theorem_list = list(theorems)
            strategy_list = list(solver_strategies)
            for pair in solver_topology:
                if len(pair) != 2:
                    continue
                t_idx, s_idx = pair
                if not (0 <= t_idx < len(theorem_list)) or not (0 <= s_idx < len(strategy_list)):
                    continue
                new_motifs.append(
                    self._build_motif(
                        fact_id=fact_id,
                        theorem_ids=[theorem_ids[t_idx]],  # 单个 theorem
                        strategy_ids=[solver_strategy_ids[s_idx]],  # 单个 solver strategy
                        role="solver",
                        fact_embedding=fact_embed,
                        theorem_map=theorem_map,
                        strategy_map=strategy_map,
                    )
                )
        
        # Type C: Topology-based motifs - Challenger role
        # 根据 challenger_topology 生成单个 T + 单个 S 的配对 motif
        if challenger_topology and challenger_strategies:
            theorem_list = list(theorems)
            strategy_list = list(challenger_strategies)
            for pair in challenger_topology:
                if len(pair) != 2:
                    continue
                t_idx, s_idx = pair
                if not (0 <= t_idx < len(theorem_list)) or not (0 <= s_idx < len(strategy_list)):
                    continue
                new_motifs.append(
                    self._build_motif(
                        fact_id=fact_id,
                        theorem_ids=[theorem_ids[t_idx]],  # 单个 theorem
                        strategy_ids=[challenger_strategy_ids[s_idx]],  # 单个 challenger strategy
                        role="challenger",
                        fact_embedding=fact_embed,
                        theorem_map=theorem_map,
                        strategy_map=strategy_map,
                    )
                )

        for motif in new_motifs:
            motif_records.append(motif.__dict__)
            fact_record_dict["related_motif_ids"].append(motif.id)

        self._save(self.fact_path, fact_records)
        self._save(self.theorem_path, theorem_records)
        self._save(self.strategy_path, strategy_records)
        self._save(self.motif_path, motif_records)

    # ---- evolution ----
    def merge_similar(self, threshold: float = 0.9) -> None:
        theorem_records = self._load(self.theorem_path)
        strategy_records = self._load(self.strategy_path)
        motif_records = self._load(self.motif_path)

        th_pair = self._find_first_similar_pair(theorem_records, threshold)
        if th_pair:
            kept_id, merged_id = th_pair
            mapping = {merged_id: kept_id}
            theorem_records[:] = [t for t in theorem_records if t["id"] != merged_id]
            for motif in motif_records:
                motif["theorem_ids"] = [mapping.get(t, t) for t in motif.get("theorem_ids", [])]
                motif["summary_embedding"] = self._summary_embedding(
                    motif.get("fact_id"),
                    motif.get("theorem_ids", []),
                    motif.get("strategy_ids", []),
                )
            self._save(self.theorem_path, theorem_records)
            self._save(self.motif_path, motif_records)
            return

        st_pair = self._find_first_similar_pair(strategy_records, threshold)
        if st_pair:
            kept_id, merged_id = st_pair
            mapping = {merged_id: kept_id}
            strategy_records[:] = [s for s in strategy_records if s["id"] != merged_id]
            for motif in motif_records:
                motif["strategy_ids"] = [mapping.get(s, s) for s in motif.get("strategy_ids", [])]
                motif["summary_embedding"] = self._summary_embedding(
                    motif.get("fact_id"),
                    motif.get("theorem_ids", []),
                    motif.get("strategy_ids", []),
                )
            self._save(self.strategy_path, strategy_records)
            self._save(self.motif_path, motif_records)
            return

    def share_strategy(self, transform_fn) -> None:
        strategy_records = self._load(self.strategy_path)
        fact_records = self._load(self.fact_path)
        motif_records = self._load(self.motif_path)
        theorem_records = self._load(self.theorem_path)
        
        if not strategy_records or not fact_records:
            return
        import random

        sampled = random.choice(strategy_records)
        sampled_id = sampled.get("id")
        original_role = sampled.get("role")
        target_role = "challenger" if original_role == "solver" else "solver"
        
        sampled_title = sampled.get("title", "").strip()
        sampled_category = sampled.get("category", "").strip()
        sampled_content = sampled.get("content", "").strip()
        
        transformed_dict = transform_fn(sampled_title, sampled_category, sampled_content, target_role)
        if not transformed_dict:
            return
        
        new_strategy_id = str(uuid.uuid4())
        transformed_title = transformed_dict.get("title", "").strip()
        transformed_description = transformed_dict.get("description", "").strip()
        transformed_content = transformed_dict.get("content", "").strip()
        
        category_embedding = self._maybe_embed(transformed_description)
        
        new_strategy = StrategyRecord(
            id=new_strategy_id,
            title=transformed_title,
            content=transformed_content,
            category=transformed_description,
            category_embedding=category_embedding,
            role=target_role,
        ).__dict__
        strategy_records.append(new_strategy)
        
        source_motif = None
        for motif in motif_records:
            strategy_ids = motif.get("strategy_ids", [])
            if sampled_id in strategy_ids:
                if motif.get("theorem_ids"):
                    source_motif = motif
                    break
                elif source_motif is None:
                    source_motif = motif
        
        if not source_motif:
            fact = fact_records[-1]
            full_strategy_map = {s["id"]: s for s in strategy_records}
            motif = self._build_motif(
                fact_id=fact["id"],
                theorem_ids=[],
                strategy_ids=[new_strategy_id],
                role=target_role,
                fact_embedding=fact.get("embedding", []),
                theorem_map={},
                strategy_map=full_strategy_map,
            )
            motif_records.append(motif.__dict__)
            fact.setdefault("related_motif_ids", []).append(motif.id)
        else:
            fact_id = source_motif.get("fact_id")
            theorem_ids = source_motif.get("theorem_ids", [])
            
            fact = self._find_by_id(self.fact_path, fact_id)
            if not fact:
                return
            
            theorem_map = {t["id"]: t for t in theorem_records}
            full_strategy_map = {s["id"]: s for s in strategy_records}
            
            new_motif = self._build_motif(
                fact_id=fact_id,
                theorem_ids=theorem_ids,
                strategy_ids=[new_strategy_id],
                role=target_role,
                fact_embedding=fact.get("embedding", []),
                theorem_map=theorem_map,
                strategy_map=full_strategy_map,
            )
            motif_records.append(new_motif.__dict__)
            fact.setdefault("related_motif_ids", []).append(new_motif.id)

        self._save(self.fact_path, fact_records)
        self._save(self.strategy_path, strategy_records)
        self._save(self.motif_path, motif_records)

    # ---- helpers ----
    def _motif_text(self, motif: dict) -> str:
        fact = self._find_by_id(self.fact_path, motif.get("fact_id"))
        theorems = [self._find_by_id(self.theorem_path, t) for t in motif.get("theorem_ids", [])]
        strategies = [self._find_by_id(self.strategy_path, s) for s in motif.get("strategy_ids", [])]
        
        parts: List[str] = []
        
        if fact:
            question = fact.get('question', '')
            solution = fact.get('solution', '')
            if solution:
                parts.append(f"Question: {question}\n{solution}")
            else:
                parts.append(f"Question: {question}")
        
        valid_theorems = [t for t in theorems if t]
        for idx, t in enumerate(valid_theorems, start=1):
            title = t.get('title', '').strip()
            content = t.get('content', '').strip()
            if title or content:
                parts.append(f"\nTheorem{idx}:")
                if title:
                    parts.append(f"\n{title}: ")
                if content:
                    parts.append(f"{content}")
        
        valid_strategies = [s for s in strategies if s]
        for idx, s in enumerate(valid_strategies, start=1):
            title = s.get('title', '').strip()
            content = s.get('content', '').strip()
            if title or content:
                parts.append(f"\nStrategy{idx}:")
                if title:
                    parts.append(f"\n{title}: ")
                if content:
                    parts.append(f"{content}")
        
        return "".join(parts)

    def _find_by_id(self, path: Path, item_id: str) -> dict | None:
        for item in self._load(path):
            if item.get("id") == item_id:
                return item
        return None

    def _maybe_embed(self, text: str) -> List[float]:
        if not (text or "").strip() or not embeddings_available():
            return []
        try:
            return get_text_embedding(text)
        except Exception as exc:
            print(f"[MemoryManager] embedding failed: {exc}")
            return []

    def _build_motif(
        self,
        *,
        fact_id: str,
        theorem_ids: List[str],
        strategy_ids: List[str],
        role: str,
        fact_embedding: List[float],
        theorem_map: Dict[str, dict],
        strategy_map: Dict[str, dict],
    ) -> MotifRecord:
        summary_embedding = self._summary_embedding(
            fact_id,
            theorem_ids,
            strategy_ids,
            fact_embedding,
            theorem_map,
            strategy_map,
        )
        return MotifRecord(
            id=str(uuid.uuid4()),
            fact_id=fact_id,
            theorem_ids=list(theorem_ids),
            strategy_ids=list(strategy_ids),
            role=role,
            summary_embedding=summary_embedding,
        )

    def _summary_embedding(
        self,
        fact_id: str,
        theorem_ids: List[str],
        strategy_ids: List[str],
        fact_embedding: List[float] | None = None,
        theorem_map: Dict[str, dict] | None = None,
        strategy_map: Dict[str, dict] | None = None,
    ) -> List[List[float]]:
        """
        Build a 3-component summary embedding:
        - [0]: fact embedding (always reserved for the fact)
        - [1]: first support embedding (from theorem_ids then strategy_ids)
        - [2]: second support embedding (from remaining theorem_ids / strategy_ids)
        If fewer than 3 real vectors are available, pad with zero vectors.
        """
        # Resolve fact embedding (Emb_0)
        fact_embedding = fact_embedding or (self._find_by_id(self.fact_path, fact_id) or {}).get("embedding", [])

        theorem_map = theorem_map or {t["id"]: t for t in self._load(self.theorem_path)}
        strategy_map = strategy_map or {s["id"]: s for s in self._load(self.strategy_path)}

        support_vectors: List[List[float]] = []

        # Traverse theorem_ids first
        for t_id in theorem_ids:
            theorem_item = theorem_map.get(t_id) or {}
            embed = theorem_item.get("category_embedding") or self._maybe_embed(
                theorem_item.get("category", "") or theorem_item.get("content", "")
            )
            if embed:
                support_vectors.append(embed)
            if len(support_vectors) >= 2:
                break

        # If still have slots, traverse strategy_ids
        if len(support_vectors) < 2:
            for s_id in strategy_ids:
                strategy_item = strategy_map.get(s_id) or {}
                embed = strategy_item.get("category_embedding") or self._maybe_embed(
                    strategy_item.get("category", "") or strategy_item.get("content", "")
                )
                if embed:
                    support_vectors.append(embed)
                if len(support_vectors) >= 2:
                    break

        # Determine embedding dimension from available vectors
        all_vectors = [v for v in [fact_embedding] + support_vectors if v]
        dim = len(all_vectors[0]) if all_vectors else 0

        def _zero_vec() -> List[float]:
            return [0.0] * dim if dim > 0 else []

        emb0 = fact_embedding if fact_embedding else _zero_vec()
        emb1 = support_vectors[0] if len(support_vectors) > 0 else _zero_vec()
        emb2 = support_vectors[1] if len(support_vectors) > 1 else _zero_vec()

        return [emb0, emb1, emb2]

    def _weighted_motif_score(self, query_embed: List[float], components: Sequence[Sequence[float]]) -> float:
        """
        Compute weighted similarity between query embedding and a 3-component motif embedding.
        """
        # Ensure exactly 3 components
        comp_list: List[Sequence[float]] = list(components)[:3]
        while len(comp_list) < 3:
            comp_list.append([])

        scores: List[float] = []
        for comp in comp_list:
            if query_embed and comp:
                scores.append(cosine_similarity(query_embed, comp))
            else:
                scores.append(0.0)

        w0, w1, w2 = self.component_weights
        return w0 * scores[0] + w1 * scores[1] + w2 * scores[2]

    def _weighted_motif_score_triple(self, query_embed: Union[List[float], List[List[float]]], components: Sequence[Sequence[float]]) -> float:
        motif_comps: List[Sequence[float]] = list(components)[:3]
        while len(motif_comps) < 3:
            motif_comps.append([])

        scores: List[float] = []

        is_flat_query = len(query_embed) > 0 and isinstance(query_embed[0], (float, int))

        if is_flat_query:
            for m_vec in motif_comps:
                if query_embed and m_vec:
                    scores.append(cosine_similarity(query_embed, m_vec))
                else:
                    scores.append(0.0)
        
        else:
            query_comps = list(query_embed)[:3]
            while len(query_comps) < 3:
                query_comps.append([])

            for i in range(3):
                q_vec = query_comps[i]
                m_vec = motif_comps[i]
                
                if q_vec and m_vec:
                    scores.append(cosine_similarity(q_vec, m_vec))
                else:

                    scores.append(0.0)

        if len(self.component_weights) >= 3:
            w0, w1, w2 = self.component_weights[:3]
            return w0 * scores[0] + w1 * scores[1] + w2 * scores[2]
        else:
            return sum(scores) / 3.0

    def _find_first_similar_pair(self, items: List[dict], threshold: float) -> tuple[str, str] | None:
        """
        找到第一对相似度 >= threshold 的实体。
        返回 (保留的id, 被合并的id)，如果没有找到则返回 None。
        """
        if not items or len(items) < 2:
            return None
        
        for i, base in enumerate(items):
            base_embed = base.get("category_embedding") or self._maybe_embed(
                base.get("category", "") or base.get("content", "")
            )
            if not base_embed:
                continue
            
            for j, other in enumerate(items):
                if i >= j:
                    continue
                other_embed = other.get("category_embedding") or self._maybe_embed(
                    other.get("category", "") or other.get("content", "")
                )
                if not other_embed:
                    continue
                
                if cosine_similarity(base_embed, other_embed) >= threshold:
                    return (base["id"], other["id"])
        
        return None

    def _merge_entities(self, items: List[dict], threshold: float) -> Dict[str, str]:
        """
        合并相似实体：只对相似度 >= threshold 的第一个进行合并。
        返回映射表 {被合并的id: 保留的id}
        """
        if not items:
            return {}
        mapping: Dict[str, str] = {}
        kept: List[dict] = []
        for base in items:
            if mapping.get(base["id"]):
                continue
            base_embed = base.get("category_embedding") or self._maybe_embed(
                base.get("category", "") or base.get("content", "")
            )
            merged = False
            for other in items:
                if other["id"] == base["id"] or mapping.get(other["id"]):
                    continue
                other_embed = other.get("category_embedding") or self._maybe_embed(
                    other.get("category", "") or other.get("content", "")
                )
                if not base_embed or not other_embed:
                    continue
                if cosine_similarity(base_embed, other_embed) >= threshold:
                    mapping[other["id"]] = base["id"]
                    merged = True
                    break
            if not base.get("category_embedding") and base_embed:
                base["category_embedding"] = base_embed
            kept.append(base)
        items.clear()
        items.extend(kept)
        return mapping


def format_motif_memories(memories: Iterable[dict]) -> str:
    return format_memories(memories)

