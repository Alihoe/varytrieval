import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from .base_component import BaseComponent
from src.utils.candidate_reranker import ComponentCandidateReranker


class TokenSimilarityDetector(BaseComponent):
    """
    Detector-style token matcher.

    This follows the classic IR idea that rare terms carry much more discriminative
    weight than common terms. It forms a small high-IDF signature from the query and
    only predicts when that signature is nearly unique and locally supported.
    """

    TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
    SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+|\s*\[\s*SEP\s*\]\s*")
    STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into", "is",
        "it", "of", "on", "or", "that", "the", "to", "was", "were", "with",
    }
    MODES = {
        # Signature sizes and recall requirements are fixed modes rather than learned
        # thresholds. They are chosen to reflect high-specificity RSJ/IDF-style matching.
        "balanced": {
            "min_signal_tokens": 6,
            "signature_size": 4,
            "reserve_size": 3,
            "min_signature_idf": 1.60,
            "min_signature_mass_coverage": 1.00,
            "min_total_mass_coverage": 0.78,
            "min_local_mass_coverage": 0.72,
            "max_candidates": 3,
            "max_docs_per_token": 5000,
        },
        "strict": {
            "min_signal_tokens": 7,
            "signature_size": 5,
            "reserve_size": 4,
            "min_signature_idf": 1.90,
            "min_signature_mass_coverage": 1.00,
            "min_total_mass_coverage": 0.86,
            "min_local_mass_coverage": 0.80,
            "max_candidates": 2,
            "max_docs_per_token": 3500,
        },
    }

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        component_cfg = config.get("components", {}).get("token_similarity_detector", {})
        mode = str(component_cfg.get("mode", "balanced")).strip().lower()
        if mode not in self.MODES:
            raise ValueError(
                f"Invalid token_similarity_detector mode '{mode}'. Expected one of: {', '.join(sorted(self.MODES))}"
            )
        params = self.MODES[mode]
        self.mode = mode
        self.component_name = "TokenSimilarityDetector"
        self.fields = list(config.get("data_selection", {}).get("collection_fields", ["title", "abstract"]))
        self.min_signal_tokens = int(params["min_signal_tokens"])
        self.signature_size = int(params["signature_size"])
        self.reserve_size = int(params["reserve_size"])
        self.min_signature_idf = float(params["min_signature_idf"])
        self.min_signature_mass_coverage = float(params["min_signature_mass_coverage"])
        self.min_total_mass_coverage = float(params["min_total_mass_coverage"])
        self.min_local_mass_coverage = float(params["min_local_mass_coverage"])
        self.max_candidates = int(params["max_candidates"])
        self.max_docs_per_token = int(params["max_docs_per_token"])
        self.doc_records: Dict[str, Dict[str, Any]] = {}
        self._token_to_doc_ids: Dict[str, List[str]] = {}
        self.idf: Dict[str, float] = {}
        self.query_debug: Dict[str, Dict[str, Any]] = {}
        self.candidate_reranker = ComponentCandidateReranker(
            config,
            component_cfg,
            "token_similarity_detector",
        )

    def _normalize_text(self, text: str) -> str:
        return unicodedata.normalize("NFKC", str(text or "").lower())

    def _tokenize(self, text: str) -> List[str]:
        return self.TOKEN_PATTERN.findall(self._normalize_text(text))

    def _keep_signal_token(self, token: str) -> bool:
        if token in self.STOPWORDS:
            return False
        if token.isdigit():
            return len(token) == 4
        return len(token) >= 3

    def _signal_counts(self, text: str) -> Counter:
        counts = Counter()
        for token in self._tokenize(text):
            if self._keep_signal_token(token):
                counts[token] += 1
        return counts

    def _split_sentences(self, text: str) -> List[str]:
        parts = [part.strip() for part in self.SENTENCE_SPLIT_PATTERN.split(str(text or ""))]
        return [part for part in parts if part]

    def _iter_doc_spans(self, paper: Dict[str, Any]) -> List[Tuple[str, str]]:
        spans: List[Tuple[str, str]] = []
        title = str(paper.get("title", "") or "").strip()
        abstract = str(paper.get("abstract", "") or "").strip()
        if title:
            spans.append(("title", title))
        if abstract:
            for sentence in self._split_sentences(abstract):
                spans.append(("abstract_sentence", sentence))
        if spans:
            return spans

        for field in self.fields:
            value = str(paper.get(field, "") or "").strip()
            if not value:
                continue
            if field == "abstract":
                for sentence in self._split_sentences(value):
                    spans.append((f"{field}_sentence", sentence))
            else:
                spans.append((field, value))
        return spans

    def set_collection(self, collection: Any):
        self.doc_records = {}
        token_to_doc_ids: Dict[str, Set[str]] = defaultdict(set)
        doc_frequency: Counter = Counter()
        self.query_debug = {}

        for paper in collection:
            doc_id = paper.get("cord_uid")
            if not doc_id:
                continue
            doc_id = str(doc_id)
            doc_counts = Counter()
            spans: List[Dict[str, Any]] = []
            for span_type, raw_text in self._iter_doc_spans(paper):
                counts = self._signal_counts(raw_text)
                if not counts:
                    continue
                spans.append(
                    {
                        "span_type": span_type,
                        "counts": counts,
                        "tokens": set(counts.keys()),
                    }
                )
                doc_counts.update(counts)
            if not doc_counts:
                continue
            token_set = set(doc_counts.keys())
            self.doc_records[doc_id] = {
                "token_counts": doc_counts,
                "token_set": token_set,
                "spans": spans,
            }
            for token in token_set:
                token_to_doc_ids[token].add(doc_id)
                doc_frequency[token] += 1

        total_docs = max(1, len(self.doc_records))
        self.idf = {
            token: float(math.log((1.0 + total_docs) / (1.0 + df)) + 1.0)
            for token, df in doc_frequency.items()
        }
        self._token_to_doc_ids = {
            token: sorted(doc_ids)
            for token, doc_ids in token_to_doc_ids.items()
            if len(doc_ids) <= self.max_docs_per_token
        }
        self.candidate_reranker.set_collection(collection)

    def _weight(self, token: str) -> float:
        return float(self.idf.get(token, 0.0))

    def _select_signature(self, query_counts: Counter) -> Optional[Dict[str, Any]]:
        signal_tokens = list(query_counts.keys())
        if len(signal_tokens) < self.min_signal_tokens:
            return None
        ranked = sorted(signal_tokens, key=lambda token: (-self._weight(token), token))
        signature = [token for token in ranked if self._weight(token) >= self.min_signature_idf][: self.signature_size]
        if len(signature) < self.signature_size:
            return None
        reserve = [token for token in ranked if token not in signature][: self.reserve_size]
        total_tokens = signature + reserve
        total_mass = sum(self._weight(token) for token in total_tokens)
        signature_mass = sum(self._weight(token) for token in signature)
        if signature_mass <= 0.0 or total_mass <= 0.0:
            return None
        return {
            "signature": signature,
            "reserve": reserve,
            "total_tokens": total_tokens,
            "total_mass": total_mass,
            "signature_mass": signature_mass,
        }

    def _intersect_postings(self, tokens: List[str]) -> Set[str]:
        postings: List[Set[str]] = []
        for token in tokens:
            doc_ids = self._token_to_doc_ids.get(token)
            if not doc_ids:
                return set()
            postings.append(set(doc_ids))
        if not postings:
            return set()
        current = postings[0]
        for posting in postings[1:]:
            current = current & posting
            if not current:
                return set()
        return current

    def _mass_coverage(self, tokens: List[str], token_set: Set[str], denominator: float) -> float:
        if denominator <= 0.0:
            return 0.0
        covered = sum(self._weight(token) for token in tokens if token in token_set)
        return covered / denominator

    def _best_local_coverage(self, tokens: List[str], signature: List[str], spans: List[Dict[str, Any]], denominator: float) -> float:
        best = 0.0
        for span in spans:
            token_set = span["tokens"]
            if not all(token in token_set for token in signature):
                continue
            best = max(best, self._mass_coverage(tokens, token_set, denominator))
        return best

    def process(self, query: str, collection: Any, dataset: str = "test") -> Optional[List[str]]:
        active_query_id = str(getattr(self, "_active_query_id", "") or "")
        query_counts = self._signal_counts(query)
        signature_info = self._select_signature(query_counts)
        if signature_info is None or not self.doc_records:
            return None

        signature = signature_info["signature"]
        reserve = signature_info["reserve"]
        total_tokens = signature_info["total_tokens"]
        candidate_doc_ids = self._intersect_postings(signature)
        if not candidate_doc_ids or len(candidate_doc_ids) > max(200, self.max_candidates * 25):
            return None

        accepted: Dict[str, Dict[str, Any]] = {}
        for doc_id in sorted(candidate_doc_ids):
            doc = self.doc_records.get(doc_id)
            if doc is None:
                continue
            token_set = doc["token_set"]
            signature_mass_cov = self._mass_coverage(signature, token_set, signature_info["signature_mass"])
            if signature_mass_cov < self.min_signature_mass_coverage:
                continue
            total_mass_cov = self._mass_coverage(total_tokens, token_set, signature_info["total_mass"])
            if total_mass_cov < self.min_total_mass_coverage:
                continue
            local_mass_cov = self._best_local_coverage(total_tokens, signature, doc["spans"], signature_info["total_mass"])
            if local_mass_cov < self.min_local_mass_coverage:
                continue
            reserve_hits = sum(1 for token in reserve if token in token_set)
            accepted[doc_id] = {
                "doc_id": doc_id,
                "score": (local_mass_cov, total_mass_cov, reserve_hits, doc_id),
                "signature_mass_coverage": signature_mass_cov,
                "total_mass_coverage": total_mass_cov,
                "local_mass_coverage": local_mass_cov,
            }

        if active_query_id:
            self.query_debug[active_query_id] = {
                "mode": self.mode,
                "signature": signature,
                "reserve": reserve,
                "candidate_doc_ids": sorted(candidate_doc_ids),
                "accepted_doc_scores": {
                    doc_id: {
                        "signature_mass_coverage": info["signature_mass_coverage"],
                        "total_mass_coverage": info["total_mass_coverage"],
                        "local_mass_coverage": info["local_mass_coverage"],
                    }
                    for doc_id, info in sorted(accepted.items())
                },
            }

        if not accepted or len(accepted) > self.max_candidates:
            return None

        ranked = sorted(
            accepted.values(),
            key=lambda item: (-item["score"][0], -item["score"][1], -item["score"][2], item["doc_id"]),
        )
        ranked_ids = [item["doc_id"] for item in ranked]
        return self.candidate_reranker.rerank(query, ranked_ids, collection, dataset=dataset)

    def process_without_threshold(self, query: str, collection: Any, dataset: str = "test") -> Optional[List[str]]:
        return self.process(query, collection, dataset=dataset)

    def calculate_similarity(self, query: str, collection: Any, target_paper_id: str, dataset: str = "test") -> float:
        return 1.0
