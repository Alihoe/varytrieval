from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
import numpy as np

class BaseComponent(ABC):
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.threshold = None
        self.mean_score = None
        self.processed_count = 0

    def get_candidate_top_k(self) -> int:
        """
        Number of candidates a component should *return* upstream for optional final reranking.

        Back-compat:
        - If `retrieval.candidate_top_k` is not set, this falls back to `retrieval.top_k`.
        - If `retrieval.candidate_top_k` is set but smaller than `retrieval.top_k`, we still
          return at least `top_k` candidates.
        """
        retrieval_cfg = (self.config or {}).get("retrieval", {}) or {}
        try:
            top_k = int(retrieval_cfg.get("top_k", 5))
        except (TypeError, ValueError):
            top_k = 5

        candidate_top_k_raw = retrieval_cfg.get("candidate_top_k", None)
        if candidate_top_k_raw is None:
            # If final cross-encoder reranking is enabled, default to retrieving a deeper
            # candidate pool so `cross_encoder.candidate_depth` can actually be used.
            cross_cfg = (self.config or {}).get("cross_encoder", {}) or {}
            if bool(cross_cfg.get("enabled", False)):
                depth_raw = cross_cfg.get("candidate_depth", cross_cfg.get("rerank_top_k", None))
                try:
                    depth = int(depth_raw) if depth_raw is not None else None
                except (TypeError, ValueError):
                    depth = None
                if depth is not None:
                    return max(0, max(top_k, depth))
            return max(0, top_k)
        try:
            candidate_top_k = int(candidate_top_k_raw)
        except (TypeError, ValueError):
            return max(0, top_k)
        return max(0, max(top_k, candidate_top_k))

    @abstractmethod
    def process(self, query: str, collection: Any) -> Optional[List[str]]:
        pass

    def process_queries_batch(
        self,
        queries: Dict[str, str],
        collection: Any,
        dataset: str = "test",
    ) -> Dict[str, List[str]]:
        results = {}
        for query_id, query_text in queries.items():
            setattr(self, "_active_query_id", str(query_id or ""))
            try:
                result = self.process(query_text, collection, dataset=dataset)
            except TypeError:
                result = self.process(query_text, collection)
            if result:
                results[query_id] = result
        return results

    def process_without_threshold(
        self,
        query: str,
        collection: Any,
        dataset: str = "test",
    ) -> Optional[List[str]]:
        try:
            return self.process(query, collection, dataset=dataset)
        except TypeError:
            return self.process(query, collection)

    def is_confident(self, results: List[str], max_score: float) -> bool:
        return len(results) > 0 and max_score >= self.threshold

    def set_threshold(self, threshold: float):
        self.threshold = threshold

    def set_mean_score(self, mean_score: float):
        self.mean_score = mean_score

    def increment_processed_count(self):
        self.processed_count += 1

    def get_processed_count(self) -> int:
        return self.processed_count

