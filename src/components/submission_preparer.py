from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.components.base_component import BaseComponent


class SubmissionPreparer(BaseComponent):
    def __init__(
        self,
        config: Dict[str, Any],
        filler_component: Optional[BaseComponent] = None,
    ):
        super().__init__(config)
        self.component_name = "SubmissionPreparer"
        self.preparer_config = dict((config or {}).get("submission_preparer", {}) or {})
        self.target_top_k = int(self.preparer_config.get("top_k", 5) or 5)
        self.filler_component = filler_component

    def process(self, query: str, collection: Any):
        raise NotImplementedError("SubmissionPreparer is a final-stage post-processor.")

    def prepare_predictions(
        self,
        queries: Dict[str, str],
        predictions: Dict[str, List[str]],
        collection: Any,
        dataset_split: str = "test",
    ) -> Dict[str, List[str]]:
        prepared: Dict[str, List[str]] = {
            str(query_id): self._trim_and_normalize(predictions.get(query_id, []))
            for query_id in queries
        }

        if self.filler_component is None:
            return prepared

        needs_fill = {
            query_id: queries[query_id]
            for query_id, current in prepared.items()
            if len(current) < self.target_top_k
        }
        if not needs_fill:
            return prepared

        fill_predictions = self.filler_component.process_queries_batch(
            needs_fill,
            collection,
            dataset=dataset_split,
        )

        for query_id, current in prepared.items():
            if len(current) >= self.target_top_k:
                continue
            seen = set(current)
            for candidate_id in fill_predictions.get(query_id, []):
                normalized = str(candidate_id or "").strip()
                if not normalized or normalized in seen:
                    continue
                current.append(normalized)
                seen.add(normalized)
                if len(current) >= self.target_top_k:
                    break
            prepared[query_id] = current[: self.target_top_k]

        return prepared

    def _trim_and_normalize(self, prediction_ids: List[str]) -> List[str]:
        cleaned: List[str] = []
        seen = set()
        for candidate_id in list(prediction_ids or []):
            normalized = str(candidate_id or "").strip()
            if not normalized or normalized in seen:
                continue
            cleaned.append(normalized)
            seen.add(normalized)
            if len(cleaned) >= self.target_top_k:
                break
        return cleaned
