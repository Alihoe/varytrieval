from typing import List, Any, Dict, Optional
from pathlib import Path
from src.components.base_component import BaseComponent
import csv
import json
import time
from src.evaluation.metrics import mean_reciprocal_rank


class SievePipeline:
    def __init__(self, components: List[BaseComponent], fallback_component: BaseComponent = None,
                 cross_encoder_reranker: BaseComponent = None, llm_reranker: BaseComponent = None,
                 submission_preparer: BaseComponent = None, config: Dict[str, Any] = None):
        self.components = components
        self.fallback_component = fallback_component
        self.cross_encoder_reranker = cross_encoder_reranker
        self.llm_reranker = llm_reranker
        self.submission_preparer = submission_preparer
        self.config = config
        self.processed_queries = {}
        self.component_stats = {}
        self.query_routing = {}
        self.query_scores = {}
        self.journal_debug_records = {}
        self.author_debug_records = {}
        self.quote_debug_records = {}
        self.title_debug_records = {}
        self.string_similarity_debug_records = {}
        self.token_similarity_debug_records = {}
        self.named_entity_detector_debug_records = {}
        self.cross_encoder_mrr_before = None
        self.cross_encoder_mrr_after = None

        all_components = components.copy()

        for comp in all_components:
            comp_name = self._get_component_name(comp)
            self.component_stats[comp_name] = 0

        if fallback_component:
            fallback_name = self._get_component_name(fallback_component)
            self.component_stats[f"{fallback_name}_fallback"] = 0

    def _get_component_name(self, component: BaseComponent) -> str:
        if hasattr(component, 'component_name'):
            return component.component_name
        if hasattr(component, 'model_name'):
            model_short = component.model_name.split('/')[-1]
            return f"SemanticRetriever_{model_short}"
        elif hasattr(component, 'candidate_model_name'):
            candidate_short = component.candidate_model_name.split('/')[-1]
            reranker_short = component.model_name.split('/')[-1]
            return f"CrossEncoder_{candidate_short}_{reranker_short}"
        return component.__class__.__name__

    @staticmethod
    def _is_journal_detector_component_name(component_name: str) -> bool:
        name = str(component_name or "").strip().lower()
        if name.endswith("_fallback"):
            name = name[:-9]
        return name.startswith("journaldetector")

    @staticmethod
    def _is_author_detector_component_name(component_name: str) -> bool:
        name = str(component_name or "").strip().lower()
        if name.endswith("_fallback"):
            name = name[:-9]
        return name.startswith("authordetector")

    @staticmethod
    def _is_quote_detector_component_name(component_name: str) -> bool:
        name = str(component_name or "").strip().lower()
        if name.endswith("_fallback"):
            name = name[:-9]
        return name.startswith("quotedetector")

    @staticmethod
    def _is_title_matcher_component_name(component_name: str) -> bool:
        name = str(component_name or "").strip().lower()
        if name.endswith("_fallback"):
            name = name[:-9]
        return name in {"titlematcher", "titlematcheren"}

    @staticmethod
    def _component_config_key(component_name: str) -> str | None:
        name = str(component_name or "").strip().lower()
        if name.endswith("_fallback"):
            name = name[:-9]
        mapping = {
            "journaldetector": "journal_detector",
            "journaldetectorde": "journal_detector_de",
            "journaldetectoren": "journal_detector_en",
            "journaldetectorfr": "journal_detector_fr",
        }
        return mapping.get(name)

    def _component_uses_raw_queries(self, component_name: str) -> bool:
        if self._is_quote_detector_component_name(component_name):
            return True
        if self._is_title_matcher_component_name(component_name):
            return True
        if self._is_string_similarity_detector_component_name(component_name):
            return True
        component_key = self._component_config_key(component_name)
        if component_key and self._is_journal_detector_component_name(component_name):
            component_cfg = self.config.get("components", {}).get(component_key, {})
            return bool(component_cfg.get("raw_query", True))
        return False

    @staticmethod
    def _is_string_similarity_detector_component_name(component_name: str) -> bool:
        name = str(component_name or "").strip().lower()
        if name.endswith("_fallback"):
            name = name[:-9]
        return name == "stringsimilaritydetector"

    @staticmethod
    def _is_token_similarity_detector_component_name(component_name: str) -> bool:
        name = str(component_name or "").strip().lower()
        if name.endswith("_fallback"):
            name = name[:-9]
        return name == "tokensimilaritydetector"

    @staticmethod
    def _is_named_entity_detector_component_name(component_name: str) -> bool:
        name = str(component_name or "").strip().lower()
        if name.endswith("_fallback"):
            name = name[:-9]
        return name == "namedentitydetector"

    @staticmethod
    def _should_log_fallback_progress(fallback_name: str) -> bool:
        return str(fallback_name or "") != "AuthorDetector"

    def _set_component_query_context(
        self,
        component: BaseComponent,
        query_id: str,
        ground_truth: Dict[str, str] = None,
    ) -> None:
        setattr(component, "_active_query_id", str(query_id or ""))
        setattr(component, "_active_gold_id", str((ground_truth or {}).get(query_id, "") or ""))

    @staticmethod
    def _clean_metadata_value(value: Any) -> str:
        return str(value or "").strip()

    def _build_paper_lookup(self, collection: Any) -> tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        paper_lookup: Dict[str, Dict[str, Any]] = {}
        title_lookup: Dict[str, Dict[str, Any]] = {}
        for paper in collection:
            pid = self._clean_metadata_value(paper.get("cord_uid", ""))
            title = self._clean_metadata_value(paper.get("title", ""))
            journal = self._clean_metadata_value(paper.get("journal", ""))
            if pid:
                paper_lookup[pid] = paper
            if not title:
                continue
            existing = title_lookup.get(title)
            if existing is None:
                title_lookup[title] = paper
                continue
            existing_journal = self._clean_metadata_value(existing.get("journal", ""))
            if journal and not existing_journal:
                title_lookup[title] = paper
        return paper_lookup, title_lookup

    def _resolve_paper_metadata(
        self,
        paper_lookup: Dict[str, Dict[str, Any]],
        title_lookup: Dict[str, Dict[str, Any]],
        paper_id: str,
        fallback_title: str = "",
        required_fields: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        required_fields = required_fields or ["title", "journal"]
        paper = paper_lookup.get(self._clean_metadata_value(paper_id), {})
        if all(self._clean_metadata_value(paper.get(field, "")) for field in required_fields):
            return paper

        resolved_title = self._clean_metadata_value(paper.get("title", ""))
        title_key = self._clean_metadata_value(fallback_title) or resolved_title
        if title_key:
            title_match = title_lookup.get(title_key, {})
            if any(self._clean_metadata_value(title_match.get(field, "")) for field in required_fields):
                merged = dict(title_match)
                if not self._clean_metadata_value(merged.get("title", "")) and resolved_title:
                    merged["title"] = resolved_title
                for field in required_fields:
                    resolved_value = self._clean_metadata_value(paper.get(field, ""))
                    if not self._clean_metadata_value(merged.get(field, "")) and resolved_value:
                        merged[field] = resolved_value
                if not self._clean_metadata_value(merged.get("cord_uid", "")) and paper_id:
                    merged["cord_uid"] = paper_id
                return merged
        return paper

    @staticmethod
    def _compute_mrr_at_5(result: List[str], gold_id: str) -> float:
        if not gold_id:
            return 0.0
        for rank, candidate_id in enumerate(result[:5], start=1):
            if str(candidate_id).strip() == gold_id:
                return 1.0 / rank
        return 0.0

    @staticmethod
    def _compute_batch_mrr_at_k(
        predictions: Dict[str, List[str]],
        ground_truth: Dict[str, str] | None,
        k: int = 5,
    ) -> float | None:
        if not ground_truth:
            return None
        true_ids = []
        pred_lists = []
        for query_id, true_paper_id in ground_truth.items():
            true_ids.append(str(true_paper_id).strip())
            pred_lists.append(predictions.get(query_id, []))
        if not true_ids:
            return None
        return float(mean_reciprocal_rank(true_ids, pred_lists, k))

    def _maybe_capture_journal_debug(
        self,
        component: BaseComponent,
        component_name: str,
        query_id: str,
        query_text: str,
        result: List[str],
        collection: Any,
        ground_truth: Dict[str, str] = None,
    ) -> None:
        if not self._is_journal_detector_component_name(component_name):
            return
        paper_lookup, title_lookup = self._build_paper_lookup(collection)
        pred_id = str(result[0]).strip() if result else ""
        pred_paper = self._resolve_paper_metadata(paper_lookup, title_lookup, pred_id)
        gold_id = str((ground_truth or {}).get(query_id, "") or "").strip()
        gold_paper = self._resolve_paper_metadata(paper_lookup, title_lookup, gold_id)
        query_debug = dict(getattr(component, "query_debug", {}).get(str(query_id), {}) or {})
        detected_journals = list(query_debug.get("detected_journals", []) or [])
        detected_journal_names = list(query_debug.get("detected_journal_names", []) or [])
        candidate_ids = list(query_debug.get("candidate_ids", []) or [])
        mrr_at_5 = self._compute_mrr_at_5(result, gold_id)
        gold_in_candidate_set = gold_id in candidate_ids if gold_id else False
        gold_candidate_rank_before_rerank = None
        if gold_in_candidate_set:
            gold_candidate_rank_before_rerank = candidate_ids.index(gold_id) + 1
        self.journal_debug_records[str(query_id)] = {
            "query_id": str(query_id),
            "query_text": str(query_text or ""),
            "detected_journals": detected_journals,
            "detected_journal_names": detected_journal_names,
            "gold_in_candidate_set": gold_in_candidate_set,
            "gold_candidate_rank_before_rerank": gold_candidate_rank_before_rerank,
            "predicted_doc_id": pred_id,
            "predicted_doc_title": self._clean_metadata_value(pred_paper.get("title", "")),
            "predicted_doc_journal": self._clean_metadata_value(pred_paper.get("journal", "")),
            "true_doc_id": gold_id,
            "true_doc_title": self._clean_metadata_value(gold_paper.get("title", "")),
            "true_doc_journal": self._clean_metadata_value(gold_paper.get("journal", "")),
            "mrr_at_5": mrr_at_5,
        }

    def _maybe_capture_author_debug(
        self,
        component: BaseComponent,
        component_name: str,
        query_id: str,
        query_text: str,
        result: List[str],
        collection: Any,
        ground_truth: Dict[str, str] = None,
    ) -> None:
        if not self._is_author_detector_component_name(component_name):
            return
        paper_lookup, title_lookup = self._build_paper_lookup(collection)
        pred_id = str(result[0]).strip() if result else ""
        pred_paper = self._resolve_paper_metadata(
            paper_lookup,
            title_lookup,
            pred_id,
            required_fields=["title", "authors"],
        )
        gold_id = str((ground_truth or {}).get(query_id, "") or "").strip()
        gold_paper = self._resolve_paper_metadata(
            paper_lookup,
            title_lookup,
            gold_id,
            required_fields=["title", "authors"],
        )
        query_debug = dict(getattr(component, "query_debug", {}).get(str(query_id), {}) or {})
        candidate_ids = list(query_debug.get("candidate_ids", []) or [])
        matched_variants = list(query_debug.get("matched_variants", []) or [])
        matched_full_variants = list(query_debug.get("matched_full_variants", []) or [])
        found_raw_variants = list(query_debug.get("found_raw_variants", []) or [])
        matched_variants_for_matching = list(query_debug.get("matched_variants_for_matching", []) or [])
        coordinated_surname_variants = list(query_debug.get("coordinated_surname_variants", []) or [])
        rejected_variants = list(query_debug.get("rejected_variants", []) or [])
        matched_variant_types = dict(query_debug.get("matched_variant_types", {}) or {})
        used_union_fallback = bool(query_debug.get("used_union_fallback", False))
        mrr_at_5 = self._compute_mrr_at_5(result, gold_id)
        gold_in_candidate_set = gold_id in candidate_ids if gold_id else False
        gold_candidate_rank_before_rerank = None
        if gold_in_candidate_set:
            gold_candidate_rank_before_rerank = candidate_ids.index(gold_id) + 1
        self.author_debug_records[str(query_id)] = {
            "query_id": str(query_id),
            "query_text": str(query_text or ""),
            "detected_author_names": matched_variants,
            "found_raw_variants": found_raw_variants,
            "matched_variants": matched_variants,
            "matched_full_variants": matched_full_variants,
            "matched_variants_for_matching": matched_variants_for_matching,
            "matched_variant_types": matched_variant_types,
            "coordinated_surname_variants": coordinated_surname_variants,
            "rejected_variants": rejected_variants,
            "used_union_fallback": used_union_fallback,
            "gold_in_candidate_set": gold_in_candidate_set,
            "gold_candidate_rank_before_rerank": gold_candidate_rank_before_rerank,
            "predicted_doc_id": pred_id,
            "predicted_doc_title": self._clean_metadata_value(pred_paper.get("title", "")),
            "predicted_doc_authors": self._clean_metadata_value(pred_paper.get("authors", "")),
            "true_doc_id": gold_id,
            "true_doc_title": self._clean_metadata_value(gold_paper.get("title", "")),
            "true_doc_authors": self._clean_metadata_value(gold_paper.get("authors", "")),
            "mrr_at_5": mrr_at_5,
        }

    def _maybe_capture_quote_debug(
        self,
        component: BaseComponent,
        component_name: str,
        query_id: str,
        query_text: str,
        result: List[str],
        collection: Any,
        ground_truth: Dict[str, str] = None,
    ) -> None:
        if not self._is_quote_detector_component_name(component_name):
            return
        paper_lookup, title_lookup = self._build_paper_lookup(collection)
        pred_id = str(result[0]).strip() if result else ""
        pred_paper = self._resolve_paper_metadata(paper_lookup, title_lookup, pred_id)
        gold_id = str((ground_truth or {}).get(query_id, "") or "").strip()
        gold_paper = self._resolve_paper_metadata(paper_lookup, title_lookup, gold_id)
        query_debug = dict(getattr(component, "query_debug", {}).get(str(query_id), {}) or {})
        detected_quotes = list(query_debug.get("detected_quotes", []) or [])
        quote_matches = list(query_debug.get("quote_matches", []) or [])
        candidate_ids = list(query_debug.get("candidate_ids", []) or [])
        candidate_scores = dict(query_debug.get("candidate_scores", {}) or {})
        mrr_at_5 = self._compute_mrr_at_5(result, gold_id)
        gold_in_candidate_set = gold_id in candidate_ids if gold_id else False
        gold_candidate_rank_before_rerank = None
        if gold_in_candidate_set:
            gold_candidate_rank_before_rerank = candidate_ids.index(gold_id) + 1
        self.quote_debug_records[str(query_id)] = {
            "query_id": str(query_id),
            "query_text": str(query_text or ""),
            "detected_quotes": detected_quotes,
            "quote_matches": quote_matches,
            "candidate_scores": candidate_scores,
            "gold_in_candidate_set": gold_in_candidate_set,
            "gold_candidate_rank_before_rerank": gold_candidate_rank_before_rerank,
            "predicted_doc_id": pred_id,
            "predicted_doc_title": self._clean_metadata_value(pred_paper.get("title", "")),
            "predicted_doc_journal": self._clean_metadata_value(pred_paper.get("journal", "")),
            "true_doc_id": gold_id,
            "true_doc_title": self._clean_metadata_value(gold_paper.get("title", "")),
            "true_doc_journal": self._clean_metadata_value(gold_paper.get("journal", "")),
            "mrr_at_5": mrr_at_5,
        }

    def _maybe_capture_title_debug(
        self,
        component: BaseComponent,
        component_name: str,
        query_id: str,
        query_text: str,
        result: List[str],
        collection: Any,
        ground_truth: Dict[str, str] = None,
    ) -> None:
        if not self._is_title_matcher_component_name(component_name):
            return
        paper_lookup, title_lookup = self._build_paper_lookup(collection)
        pred_id = str(result[0]).strip() if result else ""
        pred_paper = self._resolve_paper_metadata(paper_lookup, title_lookup, pred_id)
        gold_id = str((ground_truth or {}).get(query_id, "") or "").strip()
        gold_paper = self._resolve_paper_metadata(paper_lookup, title_lookup, gold_id)
        query_debug = dict(getattr(component, "query_debug", {}).get(str(query_id), {}) or {})
        detected_titles = list(query_debug.get("detected_titles", []) or [])
        candidate_ids = list(query_debug.get("candidate_ids", []) or [])
        candidate_scores = dict(query_debug.get("candidate_scores", {}) or {})
        mrr_at_5 = self._compute_mrr_at_5(result, gold_id)
        gold_in_candidate_set = gold_id in candidate_ids if gold_id else False
        gold_candidate_rank_before_rerank = None
        if gold_in_candidate_set:
            gold_candidate_rank_before_rerank = candidate_ids.index(gold_id) + 1
        self.title_debug_records[str(query_id)] = {
            "query_id": str(query_id),
            "query_text": str(query_text or ""),
            "detected_titles": detected_titles,
            "candidate_scores": candidate_scores,
            "gold_in_candidate_set": gold_in_candidate_set,
            "gold_candidate_rank_before_rerank": gold_candidate_rank_before_rerank,
            "predicted_doc_id": pred_id,
            "predicted_doc_title": self._clean_metadata_value(pred_paper.get("title", "")),
            "predicted_doc_journal": self._clean_metadata_value(pred_paper.get("journal", "")),
            "true_doc_id": gold_id,
            "true_doc_title": self._clean_metadata_value(gold_paper.get("title", "")),
            "true_doc_journal": self._clean_metadata_value(gold_paper.get("journal", "")),
            "mrr_at_5": mrr_at_5,
        }

    def _maybe_capture_string_similarity_debug(
        self,
        component: BaseComponent,
        component_name: str,
        query_id: str,
        query_text: str,
        result: List[str],
        collection: Any,
        ground_truth: Dict[str, str] = None,
    ) -> None:
        if not self._is_string_similarity_detector_component_name(component_name):
            return
        paper_lookup, title_lookup = self._build_paper_lookup(collection)
        pred_id = str(result[0]).strip() if result else ""
        pred_paper = self._resolve_paper_metadata(paper_lookup, title_lookup, pred_id)
        gold_id = str((ground_truth or {}).get(query_id, "") or "").strip()
        gold_paper = self._resolve_paper_metadata(paper_lookup, title_lookup, gold_id)
        query_debug = dict(getattr(component, "query_debug", {}).get(str(query_id), {}) or {})
        top_candidates = list(query_debug.get("top_candidates", []) or [])
        candidate_ids = [str(item[0]).strip() for item in top_candidates if item]
        mrr_at_5 = self._compute_mrr_at_5(result, gold_id)
        gold_in_candidate_set = gold_id in candidate_ids if gold_id else False
        gold_candidate_rank_before_rerank = None
        if gold_in_candidate_set:
            gold_candidate_rank_before_rerank = candidate_ids.index(gold_id) + 1
        self.string_similarity_debug_records[str(query_id)] = {
            "query_id": str(query_id),
            "query_text": str(query_text or ""),
            "mode": str(query_debug.get("mode", "")),
            "backend_variant": str(query_debug.get("backend_variant", "")),
            "top_candidates": top_candidates,
            "top1_score": float(query_debug.get("top1_score", 0.0) or 0.0),
            "top2_score": float(query_debug.get("top2_score", 0.0) or 0.0),
            "margin": float(query_debug.get("margin", 0.0) or 0.0),
            "near_ties": int(query_debug.get("near_ties", 0) or 0),
            "accept": bool(query_debug.get("accept", False)),
            "gates": dict(query_debug.get("gates", {}) or {}),
            "gold_in_candidate_set": gold_in_candidate_set,
            "gold_candidate_rank_before_rerank": gold_candidate_rank_before_rerank,
            "predicted_doc_id": pred_id,
            "predicted_doc_title": self._clean_metadata_value(pred_paper.get("title", "")),
            "predicted_doc_journal": self._clean_metadata_value(pred_paper.get("journal", "")),
            "true_doc_id": gold_id,
            "true_doc_title": self._clean_metadata_value(gold_paper.get("title", "")),
            "true_doc_journal": self._clean_metadata_value(gold_paper.get("journal", "")),
            "mrr_at_5": mrr_at_5,
        }

    def _maybe_capture_token_similarity_debug(
        self,
        component: BaseComponent,
        component_name: str,
        query_id: str,
        query_text: str,
        result: List[str],
        collection: Any,
        ground_truth: Dict[str, str] = None,
    ) -> None:
        if not self._is_token_similarity_detector_component_name(component_name):
            return
        paper_lookup, title_lookup = self._build_paper_lookup(collection)
        pred_id = str(result[0]).strip() if result else ""
        pred_paper = self._resolve_paper_metadata(paper_lookup, title_lookup, pred_id)
        gold_id = str((ground_truth or {}).get(query_id, "") or "").strip()
        gold_paper = self._resolve_paper_metadata(paper_lookup, title_lookup, gold_id)
        query_debug = dict(getattr(component, "query_debug", {}).get(str(query_id), {}) or {})
        candidate_ids = list(query_debug.get("candidate_doc_ids", []) or [])
        mrr_at_5 = self._compute_mrr_at_5(result, gold_id)
        gold_in_candidate_set = gold_id in candidate_ids if gold_id else False
        gold_candidate_rank_before_rerank = None
        if gold_in_candidate_set:
            gold_candidate_rank_before_rerank = candidate_ids.index(gold_id) + 1
        self.token_similarity_debug_records[str(query_id)] = {
            "query_id": str(query_id),
            "query_text": str(query_text or ""),
            "mode": str(query_debug.get("mode", "")),
            "signature": list(query_debug.get("signature", []) or []),
            "reserve": list(query_debug.get("reserve", []) or []),
            "candidate_doc_ids": candidate_ids,
            "accepted_doc_scores": dict(query_debug.get("accepted_doc_scores", {}) or {}),
            "gold_in_candidate_set": gold_in_candidate_set,
            "gold_candidate_rank_before_rerank": gold_candidate_rank_before_rerank,
            "predicted_doc_id": pred_id,
            "predicted_doc_title": self._clean_metadata_value(pred_paper.get("title", "")),
            "predicted_doc_journal": self._clean_metadata_value(pred_paper.get("journal", "")),
            "true_doc_id": gold_id,
            "true_doc_title": self._clean_metadata_value(gold_paper.get("title", "")),
            "true_doc_journal": self._clean_metadata_value(gold_paper.get("journal", "")),
            "mrr_at_5": mrr_at_5,
        }

    def _maybe_capture_named_entity_detector_debug(
        self,
        component: BaseComponent,
        component_name: str,
        query_id: str,
        query_text: str,
        result: List[str],
        collection: Any,
        ground_truth: Dict[str, str] = None,
    ) -> None:
        if not self._is_named_entity_detector_component_name(component_name):
            return
        paper_lookup, title_lookup = self._build_paper_lookup(collection)
        pred_id = str(result[0]).strip() if result else ""
        pred_paper = self._resolve_paper_metadata(
            paper_lookup, title_lookup, pred_id, required_fields=["title", "authors"]
        )
        gold_id = str((ground_truth or {}).get(query_id, "") or "").strip()
        gold_paper = self._resolve_paper_metadata(
            paper_lookup, title_lookup, gold_id, required_fields=["title", "authors"]
        )
        query_debug = dict(getattr(component, "query_debug", {}).get(str(query_id), {}) or {})
        candidates = list(query_debug.get("candidates", []) or [])
        candidate_ids = [str(c.get("doc_id", "")).strip() for c in candidates]
        top_candidate = candidates[0] if candidates else {}
        mrr_at_5 = self._compute_mrr_at_5(result, gold_id)
        gold_in_candidate_set = gold_id in candidate_ids if gold_id else False
        gold_candidate_rank = candidate_ids.index(gold_id) + 1 if gold_in_candidate_set else None
        self.named_entity_detector_debug_records[str(query_id)] = {
            "query_id": str(query_id),
            "query_text": str(query_text or ""),
            "query_qids": list(query_debug.get("query_qids", []) or []),
            "abstain_reason": str(query_debug.get("abstain_reason", "") or ""),
            "shared_entity_count": int(top_candidate.get("shared_count", 0) or 0),
            "shared_qids": list(top_candidate.get("shared_qids", []) or []),
            "all_candidates": candidates,
            "gold_in_candidate_set": gold_in_candidate_set,
            "gold_candidate_rank": gold_candidate_rank,
            "predicted_doc_id": pred_id,
            "predicted_doc_title": self._clean_metadata_value(pred_paper.get("title", "")),
            "predicted_doc_authors": self._clean_metadata_value(pred_paper.get("authors", "")),
            "true_doc_id": gold_id,
            "true_doc_title": self._clean_metadata_value(gold_paper.get("title", "")),
            "true_doc_authors": self._clean_metadata_value(gold_paper.get("authors", "")),
            "mrr_at_5": mrr_at_5,
        }

    def process_queries_batch(
        self,
        queries: Dict[str, str],
        collection: Any,
        ground_truth: Dict[str, str] = None,
        dataset_split: str = "test",
        raw_queries: Dict[str, str] | None = None,
    ) -> Dict[str, List[str]]:
        unprocessed_queries = queries.copy()
        raw_queries = raw_queries or queries
        results = {}

        for i, component in enumerate(self.components):
            if not unprocessed_queries:
                break

            comp_name = self._get_component_name(component)
            use_raw_queries = self._component_uses_raw_queries(comp_name)
            component_queries = {
                query_id: raw_queries.get(query_id, query_text) if use_raw_queries else query_text
                for query_id, query_text in unprocessed_queries.items()
            }

            print(f"Processing {len(unprocessed_queries)} queries with {comp_name}...")

            batch_results = {}
            if hasattr(component, 'process_queries_batch'):
                try:
                    batch_results = component.process_queries_batch(
                        component_queries,
                        collection,
                        dataset=dataset_split,
                    )
                except TypeError:
                    batch_results = component.process_queries_batch(component_queries, collection)
            else:
                for query_id, query_text in component_queries.items():
                    self._set_component_query_context(component, query_id, ground_truth)
                    try:
                        result = component.process(query_text, collection, dataset=dataset_split)
                    except TypeError:
                        result = component.process(query_text, collection)
                    if result:
                        batch_results[query_id] = result

            confident_queries = {}
            for query_id, result in batch_results.items():
                if result:
                    batch_scores = getattr(component, "_last_batch_top_scores", {})
                    max_score = batch_scores.get(query_id)
                    if max_score is None:
                        max_score = self._get_max_score(
                            component_queries[query_id],
                            collection,
                            component,
                            result[0],
                            dataset_split=dataset_split,
                        )
                    if component.is_confident(result, max_score):
                        results[query_id] = result
                        self._maybe_capture_journal_debug(
                            component,
                            comp_name,
                            query_id,
                            component_queries[query_id],
                            result,
                            collection,
                            ground_truth,
                        )
                        self._maybe_capture_author_debug(
                            component,
                            comp_name,
                            query_id,
                            component_queries[query_id],
                            result,
                            collection,
                            ground_truth,
                        )
                        self._maybe_capture_quote_debug(
                            component,
                            comp_name,
                            query_id,
                            component_queries[query_id],
                            result,
                            collection,
                            ground_truth,
                        )
                        self._maybe_capture_title_debug(
                            component,
                            comp_name,
                            query_id,
                            component_queries[query_id],
                            result,
                            collection,
                            ground_truth,
                        )
                        self._maybe_capture_string_similarity_debug(
                            component,
                            comp_name,
                            query_id,
                            component_queries[query_id],
                            result,
                            collection,
                            ground_truth,
                        )
                        self._maybe_capture_token_similarity_debug(
                            component,
                            comp_name,
                            query_id,
                            component_queries[query_id],
                            result,
                            collection,
                            ground_truth,
                        )
                        self._maybe_capture_named_entity_detector_debug(
                            component,
                            comp_name,
                            query_id,
                            component_queries[query_id],
                            result,
                            collection,
                            ground_truth,
                        )
                        self.component_stats[comp_name] += 1
                        self.query_routing[query_id] = comp_name
                        self.query_scores[query_id] = max_score
                        confident_queries[query_id] = unprocessed_queries[query_id]

            for query_id in confident_queries:
                del unprocessed_queries[query_id]

            print(f"  - {len(confident_queries)} queries handled, {len(unprocessed_queries)} remaining")

        if self.fallback_component and unprocessed_queries:
            fallback_name = self._get_component_name(self.fallback_component)
            if self._should_log_fallback_progress(fallback_name):
                print(f"Processing {len(unprocessed_queries)} remaining queries with fallback...")
            fallback_start = time.time()
            fallback_results = {}
            uses_default_batch = (
                type(self.fallback_component).process_queries_batch
                is BaseComponent.process_queries_batch
            )
            if hasattr(self.fallback_component, 'process_queries_batch') and not uses_default_batch:
                if self._should_log_fallback_progress(fallback_name):
                    print(f"  - invoking batch fallback component: {fallback_name}")
                try:
                    fallback_results = self.fallback_component.process_queries_batch(
                        unprocessed_queries,
                        collection,
                        dataset=dataset_split,
                    )
                except TypeError:
                    fallback_results = self.fallback_component.process_queries_batch(unprocessed_queries, collection)
            else:
                if self._should_log_fallback_progress(fallback_name):
                    print(f"  - invoking per-query fallback component: {fallback_name}")
                total_remaining = len(unprocessed_queries)
                for query_id, query_text in unprocessed_queries.items():
                    self._set_component_query_context(self.fallback_component, query_id, ground_truth)
                    try:
                        result = self.fallback_component.process_without_threshold(
                            query_text,
                            collection,
                            dataset=dataset_split,
                        )
                    except TypeError:
                        result = self.fallback_component.process_without_threshold(query_text, collection)
                    if result:
                        fallback_results[query_id] = result
                    processed = len(fallback_results)
                    if (
                        self._should_log_fallback_progress(fallback_name)
                        and processed
                        and (processed % 100 == 0 or processed == total_remaining)
                    ):
                        print(f"  - fallback handled {processed}/{total_remaining} queries so far")

            for query_id, result in fallback_results.items():
                if result:
                    results[query_id] = result
                    self._maybe_capture_journal_debug(
                        self.fallback_component,
                        fallback_name,
                        query_id,
                        unprocessed_queries[query_id],
                        result,
                        collection,
                        ground_truth,
                    )
                    self._maybe_capture_author_debug(
                        self.fallback_component,
                        fallback_name,
                        query_id,
                        unprocessed_queries[query_id],
                        result,
                        collection,
                        ground_truth,
                    )
                    self._maybe_capture_quote_debug(
                        self.fallback_component,
                        fallback_name,
                        query_id,
                        unprocessed_queries[query_id],
                        result,
                        collection,
                        ground_truth,
                    )
                    self._maybe_capture_title_debug(
                        self.fallback_component,
                        fallback_name,
                        query_id,
                        unprocessed_queries[query_id],
                        result,
                        collection,
                        ground_truth,
                    )
                    self._maybe_capture_string_similarity_debug(
                        self.fallback_component,
                        fallback_name,
                        query_id,
                        unprocessed_queries[query_id],
                        result,
                        collection,
                        ground_truth,
                    )
                    self._maybe_capture_token_similarity_debug(
                        self.fallback_component,
                        fallback_name,
                        query_id,
                        unprocessed_queries[query_id],
                        result,
                        collection,
                        ground_truth,
                    )
                    self._maybe_capture_named_entity_detector_debug(
                        self.fallback_component,
                        fallback_name,
                        query_id,
                        unprocessed_queries[query_id],
                        result,
                        collection,
                        ground_truth,
                    )
                    self.component_stats[f"{fallback_name}_fallback"] += 1
                    self.query_routing[query_id] = f"{fallback_name}_fallback"
                    batch_scores = getattr(self.fallback_component, "_last_batch_top_scores", {})
                    max_score = batch_scores.get(query_id)
                    if max_score is None:
                        max_score = self._get_max_score(
                            unprocessed_queries[query_id],
                            collection,
                            self.fallback_component,
                            result[0],
                            dataset_split=dataset_split,
                        )
                    self.query_scores[query_id] = max_score
                    del unprocessed_queries[query_id]

            elapsed = time.time() - fallback_start
            if self._should_log_fallback_progress(fallback_name):
                print(f"  - {len(fallback_results)} queries handled by fallback in {elapsed:.1f}s")

        for query_id in unprocessed_queries:
            results[query_id] = []
            self.query_routing[query_id] = "unhandled"
            self.query_scores[query_id] = 0.0

        if self.cross_encoder_reranker is not None:
            mrr_before_rerank = self._compute_batch_mrr_at_k(results, ground_truth, 5)
            self.cross_encoder_mrr_before = mrr_before_rerank
            if mrr_before_rerank is not None:
                print(f"MRR@5 before rerank: {mrr_before_rerank:.4f}")
            print(
                f"Applying final cross-encoder reranking to {len(results)} queries "
                f"with {self._get_component_name(self.cross_encoder_reranker)}..."
            )
            results = self.cross_encoder_reranker.rerank_results_batch(
                queries,
                results,
                dataset_split=dataset_split,
            )
            mrr_after_rerank = self._compute_batch_mrr_at_k(results, ground_truth, 5)
            self.cross_encoder_mrr_after = mrr_after_rerank
            if mrr_after_rerank is not None:
                print(f"MRR@5 after rerank: {mrr_after_rerank:.4f}")
        if self.llm_reranker is not None:
            llm_cfg = (self.config or {}).get("llm_reranker", {})
            rerank_only_fallback = bool(llm_cfg.get("only_fallback", False))
            if rerank_only_fallback:
                llm_query_ids = [
                    query_id
                    for query_id, routing in self.query_routing.items()
                    if str(routing or "").endswith("_fallback")
                ]
                llm_queries = {query_id: queries[query_id] for query_id in llm_query_ids if query_id in queries}
                llm_results = {query_id: results[query_id] for query_id in llm_query_ids if query_id in results}
                llm_ground_truth = (
                    {query_id: ground_truth[query_id] for query_id in llm_query_ids if ground_truth and query_id in ground_truth}
                    if ground_truth is not None
                    else None
                )
                print(
                    f"Applying final LLM reranking to {len(llm_results)} fallback queries "
                    f"with {self._get_component_name(self.llm_reranker)}..."
                )
                reranked_subset = self.llm_reranker.rerank_results_batch(
                    llm_queries,
                    llm_results,
                    dataset_split=dataset_split,
                    ground_truth=llm_ground_truth,
                )
                results.update(reranked_subset)
            else:
                print(
                    f"Applying final LLM reranking to {len(results)} queries "
                    f"with {self._get_component_name(self.llm_reranker)}..."
                )
                results = self.llm_reranker.rerank_results_batch(
                    queries,
                    results,
                    dataset_split=dataset_split,
                    ground_truth=ground_truth,
                )
        if self.submission_preparer is not None:
            print(
                f"Applying final submission preparation to {len(results)} queries "
                f"with {self._get_component_name(self.submission_preparer)}..."
            )
            results = self.submission_preparer.prepare_predictions(
                queries,
                results,
                collection,
                dataset_split=dataset_split,
            )

        self.processed_queries = results
        return results

    def _get_max_score(
        self,
        query: str,
        collection: Any,
        component: BaseComponent,
        top_result: str,
        dataset_split: str = "test",
    ) -> float:
        if hasattr(component, 'calculate_similarity'):
            try:
                return component.calculate_similarity(query, collection, top_result, dataset=dataset_split)
            except TypeError:
                return component.calculate_similarity(query, collection, top_result)
        return 1.0

    def print_statistics(self, ground_truth: Dict[str, str] = None):
        total_queries = len(self.processed_queries)
        component_correct_pairs: Dict[str, int] = {}
        if ground_truth:
            for query_id, true_paper_id in ground_truth.items():
                routing = self.query_routing.get(query_id)
                preds = self.processed_queries.get(query_id, [])
                true_id_norm = str(true_paper_id).strip()
                pred_ids = [str(pred_id).strip() for pred_id in preds[:5]]
                if routing and true_id_norm and true_id_norm in pred_ids:
                    component_correct_pairs[routing] = component_correct_pairs.get(routing, 0) + 1

        for comp_name, count in self.component_stats.items():
            percentage = (count / total_queries * 100) if total_queries > 0 else 0
            if ground_truth:
                correct_pairs = component_correct_pairs.get(comp_name, 0)
                print(f"{comp_name}: {count} queries ({percentage:.1f}%), {correct_pairs} correct pairs")
            else:
                print(f"{comp_name}: {count} predicted queries ({percentage:.1f}%)")

        unhandled_count = sum(1 for routing in self.query_routing.values() if routing == "unhandled")
        unhandled_percentage = (unhandled_count / total_queries * 100) if total_queries > 0 else 0
        print(f"Unhandled cases: {unhandled_count} ({unhandled_percentage:.1f}%)")

    def evaluate_performance(self, ground_truth: Dict[str, str] = None) -> Dict[str, float]:
        if not ground_truth:
            return {}

        predictions = []
        true_ids = []

        for query_id, true_paper_id in ground_truth.items():
            if query_id in self.processed_queries:
                predictions.append(self.processed_queries[query_id])
                true_ids.append(true_paper_id)

        mrr_scores = {}
        for k in [1, 3, 5, 10]:
            mrr_scores[f"MRR@{k}"] = mean_reciprocal_rank(true_ids, predictions, k)

        return mrr_scores

    def get_statistics(self, ground_truth: Dict[str, str] = None) -> dict:
        total_queries = len(self.processed_queries)
        performance_metrics = self.evaluate_performance(ground_truth)

        stats = {
            'performance_metrics': performance_metrics,
            'total_queries': total_queries,
            'component_performance': self.component_stats.copy(),
            'query_routing': self.query_routing,
            'query_scores': {k: float(v) for k, v in self.query_scores.items()}
        }

        return stats

    def save_statistics(self, output_path: str, ground_truth: Dict[str, str] = None):
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)

        stats = self.get_statistics(ground_truth)
        with open(output_path, 'w') as f:
            json.dump(stats, f, indent=2)

    def save_debug_records(self, output_path: str) -> None:
        output_file = Path(output_path)
        self.save_journal_debug_records(str(output_file))
        self.save_author_debug_records(str(output_file.with_name("author_detector_debug.tsv")))
        self.save_quote_debug_records(str(output_file.with_name("quote_detector_debug.tsv")))
        self.save_title_debug_records(str(output_file.with_name("title_matcher_debug.tsv")))
        self.save_string_similarity_debug_records(str(output_file.with_name("string_similarity_detector_debug.tsv")))
        self.save_token_similarity_debug_records(str(output_file.with_name("token_similarity_detector_debug.tsv")))
        self.save_named_entity_detector_debug_records(str(output_file.with_name("named_entity_detector_debug.tsv")))

    def save_journal_debug_records(self, output_path: str) -> None:
        if not self.journal_debug_records:
            return

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "query_id",
            "query_text",
            "detected_journals",
            "detected_journal_names",
            "gold_in_candidate_set",
            "gold_candidate_rank_before_rerank",
            "predicted_doc_id",
            "predicted_doc_title",
            "predicted_doc_journal",
            "true_doc_id",
            "true_doc_title",
            "true_doc_journal",
            "mrr_at_5",
        ]
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for row in self.journal_debug_records.values():
                out_row = dict(row)
                out_row["detected_journals"] = json.dumps(out_row.get("detected_journals", []), ensure_ascii=False)
                out_row["detected_journal_names"] = json.dumps(
                    out_row.get("detected_journal_names", []),
                    ensure_ascii=False,
                )
                writer.writerow(out_row)

    def save_author_debug_records(self, output_path: str) -> None:
        if not self.author_debug_records:
            return

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "query_id",
            "query_text",
            "detected_author_names",
            "found_raw_variants",
            "matched_variants",
            "matched_full_variants",
            "matched_variants_for_matching",
            "matched_variant_types",
            "coordinated_surname_variants",
            "rejected_variants",
            "used_union_fallback",
            "gold_in_candidate_set",
            "gold_candidate_rank_before_rerank",
            "predicted_doc_id",
            "predicted_doc_title",
            "predicted_doc_authors",
            "true_doc_id",
            "true_doc_title",
            "true_doc_authors",
            "mrr_at_5",
        ]
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for row in self.author_debug_records.values():
                out_row = dict(row)
                for json_field in (
                    "detected_author_names",
                    "found_raw_variants",
                    "matched_variants",
                    "matched_full_variants",
                    "matched_variants_for_matching",
                    "coordinated_surname_variants",
                    "rejected_variants",
                    "matched_variant_types",
                ):
                    out_row[json_field] = json.dumps(out_row.get(json_field, []), ensure_ascii=False)
                writer.writerow(out_row)

    def save_quote_debug_records(self, output_path: str) -> None:
        if not self.quote_debug_records:
            return

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "query_id",
            "query_text",
            "detected_quotes",
            "quote_matches",
            "candidate_scores",
            "gold_in_candidate_set",
            "gold_candidate_rank_before_rerank",
            "predicted_doc_id",
            "predicted_doc_title",
            "predicted_doc_journal",
            "true_doc_id",
            "true_doc_title",
            "true_doc_journal",
            "mrr_at_5",
        ]
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for row in self.quote_debug_records.values():
                out_row = dict(row)
                for json_field in ("detected_quotes", "quote_matches", "candidate_scores"):
                    out_row[json_field] = json.dumps(out_row.get(json_field, []), ensure_ascii=False)
                writer.writerow(out_row)

    def save_title_debug_records(self, output_path: str) -> None:
        if not self.title_debug_records:
            return

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "query_id",
            "query_text",
            "detected_titles",
            "candidate_scores",
            "gold_in_candidate_set",
            "gold_candidate_rank_before_rerank",
            "predicted_doc_id",
            "predicted_doc_title",
            "predicted_doc_journal",
            "true_doc_id",
            "true_doc_title",
            "true_doc_journal",
            "mrr_at_5",
        ]
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for row in self.title_debug_records.values():
                out_row = dict(row)
                for json_field in ("detected_titles", "candidate_scores"):
                    out_row[json_field] = json.dumps(out_row.get(json_field, []), ensure_ascii=False)
                writer.writerow(out_row)

    def save_string_similarity_debug_records(self, output_path: str) -> None:
        if not self.string_similarity_debug_records:
            return

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "query_id",
            "query_text",
            "mode",
            "backend_variant",
            "top_candidates",
            "top1_score",
            "top2_score",
            "margin",
            "near_ties",
            "accept",
            "gates",
            "gold_in_candidate_set",
            "gold_candidate_rank_before_rerank",
            "predicted_doc_id",
            "predicted_doc_title",
            "predicted_doc_journal",
            "true_doc_id",
            "true_doc_title",
            "true_doc_journal",
            "mrr_at_5",
        ]
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for row in self.string_similarity_debug_records.values():
                out_row = dict(row)
                for json_field in ("top_candidates", "gates"):
                    out_row[json_field] = json.dumps(out_row.get(json_field, []), ensure_ascii=False)
                writer.writerow(out_row)

    def save_token_similarity_debug_records(self, output_path: str) -> None:
        if not self.token_similarity_debug_records:
            return

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "query_id",
            "query_text",
            "mode",
            "signature",
            "reserve",
            "candidate_doc_ids",
            "accepted_doc_scores",
            "gold_in_candidate_set",
            "gold_candidate_rank_before_rerank",
            "predicted_doc_id",
            "predicted_doc_title",
            "predicted_doc_journal",
            "true_doc_id",
            "true_doc_title",
            "true_doc_journal",
            "mrr_at_5",
        ]
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for row in self.token_similarity_debug_records.values():
                out_row = dict(row)
                for json_field in ("signature", "reserve", "candidate_doc_ids", "accepted_doc_scores"):
                    out_row[json_field] = json.dumps(out_row.get(json_field, []), ensure_ascii=False)
                writer.writerow(out_row)

    def save_named_entity_detector_debug_records(self, output_path: str) -> None:
        if not self.named_entity_detector_debug_records:
            return

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "query_id",
            "query_text",
            "query_qids",
            "abstain_reason",
            "shared_entity_count",
            "shared_qids",
            "all_candidates",
            "gold_in_candidate_set",
            "gold_candidate_rank",
            "predicted_doc_id",
            "predicted_doc_title",
            "predicted_doc_authors",
            "true_doc_id",
            "true_doc_title",
            "true_doc_authors",
            "mrr_at_5",
        ]
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for row in self.named_entity_detector_debug_records.values():
                out_row = dict(row)
                for json_field in ("query_qids", "shared_qids", "all_candidates"):
                    out_row[json_field] = json.dumps(out_row.get(json_field, []), ensure_ascii=False)
                writer.writerow(out_row)
