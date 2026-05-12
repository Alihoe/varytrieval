from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from src.components.semantic_retriever import SemanticRetriever
from src.utils.semantic_model_utils import resolve_semantic_model_reference


class ComponentCandidateReranker:
    """
    Component-level reranking: re-orders a candidate list produced by some component (e.g. journal detector)
    using an embedding model configured under:

      components.<component>.candidate_reranker:
        enabled: true
        model: <semantic model ref>
    """

    _shared_retrievers: Dict[str, SemanticRetriever] = {}

    def __init__(self, config: Dict[str, Any], component_cfg: Optional[Dict[str, Any]], component_name: str):
        self.config = config
        self.component_name = component_name
        self.component_cfg = component_cfg or {}
        rerank_cfg = self.component_cfg.get("candidate_reranker", {})
        self.enabled = bool(rerank_cfg.get("enabled", False))
        self.model_ref = rerank_cfg.get("model")
        dataset = rerank_cfg.get("dataset") or config.get("execution", {}).get("inference_split", "test")
        self.dataset = str(dataset).strip().lower()
        if self.dataset == "val":
            self.dataset = "dev"

        self.model_name: Optional[str] = None
        self.retriever: Optional[SemanticRetriever] = None

        if not self.enabled:
            return

        semantic_models = config.get("semantic_models", {})
        self.model_name = resolve_semantic_model_reference(self.model_ref, semantic_models)
        if self.model_name is None:
            raise ValueError(
                f"{self.component_name}.candidate_reranker.model='{self.model_ref}' does not match any semantic model."
            )

    def _shared_retriever_key(self) -> str:
        semantic_models = self.config.get("semantic_models", {})
        model_cfg = semantic_models.get(self.model_name or "", {})
        payload = {
            "model_name": self.model_name,
            "dataset": self.dataset,
            "dataset_profile": self.config.get("data", {}).get("dataset_profile"),
            "retrieval_chunking": self.config.get("retrieval_chunking", {}),
            "data_selection": self.config.get("data_selection", {}),
            "semantic_model_cfg": model_cfg,
        }
        return json.dumps(payload, sort_keys=True, default=str)

    def _get_or_create_retriever(self) -> SemanticRetriever:
        key = self._shared_retriever_key()
        retriever = self._shared_retrievers.get(key)
        if retriever is None:
            retriever = SemanticRetriever(self.config, self.model_name)
            retriever.initialize_model()
            self._shared_retrievers[key] = retriever
        return retriever

    def set_collection(self, collection: Any) -> None:
        if not self.enabled or self.model_name is None:
            return
        if self.retriever is None:
            self.retriever = self._get_or_create_retriever()
        self.retriever.set_collection(collection)

    def rerank(
        self,
        query: str,
        candidate_ids: List[str],
        collection: Any,
        dataset: Optional[str] = None,
    ) -> List[str]:
        if not self.enabled or self.retriever is None or len(candidate_ids) <= 1:
            return candidate_ids

        if self.retriever.embeddings is None or self.retriever.collection_ids is None:
            self.retriever.set_collection(collection)

        effective_dataset = str(dataset or self.dataset).strip().lower()
        if effective_dataset == "val":
            effective_dataset = "dev"

        query_embedding = self.retriever.get_cached_query_embedding(query, dataset=effective_dataset)
        if query_embedding is None:
            query_embedding = self.retriever.encode_query(query, dataset=effective_dataset)
        if getattr(query_embedding, "ndim", 1) == 2:
            query_embedding = query_embedding.flatten()

        doc_id_to_idx = {str(doc_id): idx for idx, doc_id in enumerate(self.retriever.collection_ids)}
        scored = []
        for original_index, paper_id in enumerate(candidate_ids):
            target_index = doc_id_to_idx.get(str(paper_id))
            if target_index is None:
                score = float("-inf")
            else:
                target_embedding = self.retriever.embeddings[target_index]
                score = float(target_embedding.dot(query_embedding))
            scored.append((paper_id, score, original_index))

        scored.sort(key=lambda item: (-item[1], item[2]))
        return [paper_id for paper_id, _, _ in scored]
