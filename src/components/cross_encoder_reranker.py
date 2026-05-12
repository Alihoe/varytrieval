from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.components.base_component import BaseComponent


class CrossEncoderReranker(BaseComponent):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        cross_cfg = config.get("cross_encoder", {})
        self.model_name = str(cross_cfg.get("reranker_model", "BAAI/bge-reranker-v2-gemma") or "").strip()
        self.local_model_path = str(cross_cfg.get("local_model_path", "") or "").strip()
        self.candidate_depth = int(cross_cfg.get("candidate_depth", 10) or 10)
        self.final_top_k = int(config.get("retrieval", {}).get("top_k", 5) or 5)
        self.batch_size = int(cross_cfg.get("inference_batch_size", 8) or 8)
        self.max_length = int(cross_cfg.get("max_length", 512) or 512)
        self.component_name = f"CrossEncoder_{self.model_name.split('/')[-1]}_d{self.candidate_depth}"
        self.collection = None
        self.doc_text_lookup: Dict[str, str] = {}
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _combine_document_text(doc: Dict[str, Any]) -> str:
        title = str(doc.get("title", "") or "").strip()
        abstract = str(doc.get("abstract", "") or "").strip()
        if title and abstract:
            return f"{title} [SEP] {abstract}"
        return title or abstract

    def _model_source(self) -> str:
        if self.local_model_path:
            return self.local_model_path
        return self.model_name

    def _load_model(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        source = self._model_source()
        self.tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(source, trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()

    def set_collection(self, collection: Any):
        self.collection = collection
        self.doc_text_lookup = {}
        for doc in collection:
            doc_id = str(doc.get("cord_uid", "") or "").strip()
            if not doc_id:
                continue
            text = self._combine_document_text(doc)
            if text:
                self.doc_text_lookup[doc_id] = text

    def _score_pairs(self, query: str, candidate_ids: List[str]) -> List[Tuple[str, float]]:
        self._load_model()
        valid_ids: List[str] = []
        docs: List[str] = []
        for candidate_id in candidate_ids:
            normalized = str(candidate_id or "").strip()
            doc_text = self.doc_text_lookup.get(normalized)
            if not normalized or not doc_text:
                continue
            valid_ids.append(normalized)
            docs.append(doc_text)
        if not valid_ids:
            return []

        all_scores: List[float] = []
        for start in range(0, len(docs), self.batch_size):
            batch_docs = docs[start : start + self.batch_size]
            encoded = self.tokenizer(
                [query] * len(batch_docs),
                batch_docs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = encoded.to(self.device)
            with torch.inference_mode():
                logits = self.model(**encoded).logits
            if logits.ndim == 1:
                scores = logits
            elif logits.shape[-1] == 1:
                scores = logits.view(-1)
            else:
                scores = logits[:, -1]
            all_scores.extend(scores.detach().float().cpu().tolist())
        return list(zip(valid_ids, all_scores))

    def rerank_candidates(self, query: str, candidate_ids: List[str]) -> List[str]:
        if len(candidate_ids) <= 1:
            return candidate_ids[: self.final_top_k]
        prefix = [str(candidate_id) for candidate_id in candidate_ids[: self.candidate_depth]]
        tail = [str(candidate_id) for candidate_id in candidate_ids[self.candidate_depth :]]
        scored = self._score_pairs(query, prefix)
        score_lookup = {candidate_id: score for candidate_id, score in scored}
        ranked_prefix = [
            candidate_id
            for candidate_id, _score in sorted(score_lookup.items(), key=lambda item: item[1], reverse=True)
        ]
        seen = set(ranked_prefix)
        unresolved_prefix = [candidate_id for candidate_id in prefix if candidate_id not in seen]
        combined = ranked_prefix + unresolved_prefix + tail
        deduped: List[str] = []
        seen = set()
        for candidate_id in combined:
            if candidate_id and candidate_id not in seen:
                deduped.append(candidate_id)
                seen.add(candidate_id)
        return deduped[: self.final_top_k]

    def rerank_results_batch(
        self,
        queries: Dict[str, str],
        results: Dict[str, List[str]],
        dataset_split: str = "test",
    ) -> Dict[str, List[str]]:
        reranked: Dict[str, List[str]] = {}
        total = len(results)
        for index, (query_id, candidate_ids) in enumerate(results.items(), start=1):
            query_text = queries.get(query_id, "")
            if not query_text or not candidate_ids:
                reranked[query_id] = candidate_ids[: self.final_top_k]
                continue
            reranked[query_id] = self.rerank_candidates(query_text, candidate_ids)
            if total and (index == 1 or index == total or index % 25 == 0):
                print(f"  - reranked {index}/{total} queries")
        return reranked

    def process(self, query: str, collection: Any) -> Optional[List[str]]:
        return []

    def process_without_threshold(self, query: str, collection: Any, dataset: str = "test") -> Optional[List[str]]:
        return []

    def calculate_similarity(self, query: str, collection: Any, target_paper_id: str, dataset: str = "test") -> float:
        scored = self._score_pairs(query, [str(target_paper_id)])
        if not scored:
            return 0.0
        return float(scored[0][1])
