import re
import unicodedata
from typing import Any, Dict, List, Optional
from .base_component import BaseComponent
from src.data.full_text_index import FullTextIndex
from src.utils.candidate_reranker import ComponentCandidateReranker


class QuoteDetector(BaseComponent):
    MIN_QUOTE_WORDS = 5
    MAX_UNIQUE_CANDIDATES = 3
    TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
    # For the MIN_QUOTE_WORDS gate, treat hyphenated compounds (e.g. "state-of-the-art")
    # as a single word, so short generic hyphen-phrases don't pass the threshold.
    WORDCOUNT_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
    MULTISPACE_PATTERN = re.compile(r"\s+")
    PUNCT_SPACE_PATTERN = re.compile(r"\s*([,.;:!?(){}\[\]\"'])\s*")
    _TITLE_STOPWORDS = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
    QUOTE_PATTERNS = [
        re.compile(r"\"([^\"]+)\""),
        re.compile(r"“([^”]+)”"),
        re.compile(r"'([^']+)'"),
    ]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.full_text_index = FullTextIndex(config)
        self.query_debug: Dict[str, Dict[str, Any]] = {}
        self.candidate_reranker = ComponentCandidateReranker(
            config,
            config.get("components", {}).get("quote_detector", {}),
            "quote_detector",
        )

        # Title-overlap expansion index (built in set_collection). Used to add likely preprint/journal siblings.
        self._title_to_doc_ids: Dict[str, List[str]] = {}
        self._title_key_to_signal_tokens: Dict[str, set[str]] = {}
        self._token_to_title_keys: Dict[str, List[str]] = {}
        self._too_common_title_tokens: set[str] = set()
        self._title_sib_enabled = True
        self._title_sib_max_token_df = 2500
        self._title_sib_min_shared = 6
        self._title_sib_min_ratio = 0.70
        self._title_sib_max_titles = 8

    def _normalize_spacing(self, text: str) -> str:
        text = self.PUNCT_SPACE_PATTERN.sub(r" \1 ", text)
        text = self.MULTISPACE_PATTERN.sub(" ", text).strip()
        return text

    def _normalize_text(self, text: str) -> str:
        norm = unicodedata.normalize("NFKC", str(text).lower())
        norm = self._normalize_spacing(norm)
        return self.MULTISPACE_PATTERN.sub(" ", norm).strip()

    def _word_count(self, text: str) -> int:
        return len(self.WORDCOUNT_TOKEN_PATTERN.findall(text))

    def _extract_quotes(self, query: str) -> List[str]:
        normalized = self._normalize_spacing(str(query or ""))
        found: List[str] = []
        seen = set()
        for pattern in self.QUOTE_PATTERNS:
            for m in pattern.finditer(normalized):
                q = self._normalize_text(m.group(1))
                if not q:
                    continue
                if self._word_count(q) < self.MIN_QUOTE_WORDS:
                    continue
                if q in seen:
                    continue
                seen.add(q)
                found.append(q)
        return found

    def set_collection(self, collection: Any):
        self.full_text_index.build(collection)
        self.query_debug = {}
        self.candidate_reranker.set_collection(collection)

        # Build a capped inverted index over normalized titles for overlap-based sibling expansion.
        # This is intentionally lightweight: it is only used to expand a handful of quote-matched docs.
        self._title_to_doc_ids = dict(self.full_text_index.title_to_doc_ids or {})
        self._title_key_to_signal_tokens = {}
        self._token_to_title_keys = {}
        self._too_common_title_tokens = set()

        comp_cfg = (self.config or {}).get("components", {}).get("quote_detector", {}) or {}
        exp_cfg = comp_cfg.get("title_sibling_expansion", {}) or {}
        self._title_sib_enabled = bool(exp_cfg.get("enabled", True))
        self._title_sib_max_token_df = int(exp_cfg.get("max_token_df", 2500))
        self._title_sib_min_shared = int(exp_cfg.get("min_shared_tokens", 6))
        self._title_sib_min_ratio = float(exp_cfg.get("min_ratio", 0.70))
        self._title_sib_max_titles = int(exp_cfg.get("max_titles", 8))

        if not self._title_sib_enabled or not self._title_to_doc_ids:
            return

        def _keep_signal_token(t: str) -> bool:
            if not t or t in self._TITLE_STOPWORDS:
                return False
            if t.isdigit():
                return len(t) == 4
            return len(t) >= 3

        token_df: Dict[str, int] = {}
        for title_key in self._title_to_doc_ids.keys():
            toks = set(self.TOKEN_PATTERN.findall(title_key))
            sig = {t for t in toks if _keep_signal_token(t)}
            self._title_key_to_signal_tokens[title_key] = sig
            for t in sig:
                token_df[t] = token_df.get(t, 0) + 1

        self._too_common_title_tokens = {t for t, c in token_df.items() if c > self._title_sib_max_token_df}

        for title_key, sig in self._title_key_to_signal_tokens.items():
            if not sig:
                continue
            for t in sig:
                if t in self._too_common_title_tokens:
                    continue
                self._token_to_title_keys.setdefault(t, []).append(title_key)

    def process(self, query: str, collection: Any, dataset: str = "test") -> Optional[List[str]]:
        active_query_id = str(getattr(self, "_active_query_id", "") or "")
        quotes = self._extract_quotes(query)
        if not quotes:
            return None

        candidate_scores: Dict[str, int] = {}
        quote_matches: List[Dict[str, Any]] = []
        for quote in quotes:
            docs = self.full_text_index.find_docs_with_exact_quote(quote)
            matched_doc_ids = sorted(str(doc_id) for doc_id in docs)
            quote_matches.append(
                {
                    "detected_quote": quote,
                    "matched_doc_ids": matched_doc_ids,
                    "match_count": len(matched_doc_ids),
                }
            )
            for doc_id in docs:
                candidate_scores[doc_id] = candidate_scores.get(doc_id, 0) + 1

        if not candidate_scores:
            return None

        # Ambiguity guard is based on the number of distinct quote-matched docs.
        # Title grouping expansion (below) should not trip this guard.
        if len(candidate_scores) > self.MAX_UNIQUE_CANDIDATES:
            return None

        # Expand candidates with title siblings (e.g., journal vs preprint variants).
        # Use token-overlap over normalized titles; exact-title matches are a subset of this.
        title_sibling_expansion: List[Dict[str, Any]] = []
        expanded_scores: Dict[str, int] = dict(candidate_scores)

        def _signal_len(title_key: str) -> int:
            sig = self._title_key_to_signal_tokens.get(title_key) or set()
            if not sig:
                return 0
            return sum(1 for t in sig if t not in self._too_common_title_tokens)

        for doc_id, score in list(candidate_scores.items()):
            title_norm = self.full_text_index.get_title_norm(str(doc_id))
            if not title_norm:
                continue

            seed_added: set[str] = set()

            # Exact-title siblings (high precision).
            for sib_id in list(self._title_to_doc_ids.get(title_norm, []) or []):
                sib_id = str(sib_id)
                if sib_id == str(doc_id):
                    continue
                if sib_id in expanded_scores:
                    expanded_scores[sib_id] = max(int(expanded_scores[sib_id]), int(score))
                    continue
                expanded_scores[sib_id] = int(score)
                seed_added.add(sib_id)

            # Overlap expansion for near-duplicate titles.
            if self._title_sib_enabled and title_norm in self._title_key_to_signal_tokens and self._token_to_title_keys:
                seed_sig = self._title_key_to_signal_tokens.get(title_norm) or set()
                seed_sig = {t for t in seed_sig if t not in self._too_common_title_tokens}
                if seed_sig:
                    overlap_counts: Dict[str, int] = {}
                    for t in seed_sig:
                        for other_title in self._token_to_title_keys.get(t, []):
                            if other_title == title_norm:
                                continue
                            overlap_counts[other_title] = overlap_counts.get(other_title, 0) + 1

                    scored: List[tuple[str, float, int]] = []
                    for other_title, shared in overlap_counts.items():
                        if shared < self._title_sib_min_shared:
                            continue
                        denom = _signal_len(other_title)
                        if denom <= 0:
                            continue
                        ratio = shared / float(denom)
                        if ratio < self._title_sib_min_ratio:
                            continue
                        scored.append((other_title, ratio, shared))

                    if scored:
                        scored.sort(key=lambda x: (-x[1], -x[2], x[0]))
                        for other_title, ratio, shared in scored[: self._title_sib_max_titles]:
                            for sib_id in list(self._title_to_doc_ids.get(other_title, []) or []):
                                sib_id = str(sib_id)
                                if sib_id in expanded_scores:
                                    expanded_scores[sib_id] = max(int(expanded_scores[sib_id]), int(score))
                                    continue
                                expanded_scores[sib_id] = int(score)
                                seed_added.add(sib_id)
                            title_sibling_expansion.append(
                                {
                                    "seed_doc_id": str(doc_id),
                                    "seed_title_norm": title_norm,
                                    "matched_title_norm": other_title,
                                    "overlap_ratio": float(ratio),
                                    "overlap_shared_tokens": int(shared),
                                }
                            )

            if seed_added:
                title_sibling_expansion.append(
                    {
                        "seed_doc_id": str(doc_id),
                        "seed_title_norm": title_norm,
                        "added_sibling_doc_ids": sorted(seed_added),
                    }
                )

        candidate_scores = expanded_scores

        if active_query_id:
            self.query_debug[active_query_id] = {
                "detected_quotes": list(quotes),
                "quote_matches": quote_matches,
                "candidate_ids": sorted(str(x) for x in candidate_scores.keys()),
                "candidate_scores": dict(sorted(((str(k), int(v)) for k, v in candidate_scores.items()), key=lambda x: x[0])),
                "title_sibling_expansion": title_sibling_expansion,
            }

        ranked = sorted(candidate_scores.items(), key=lambda x: (-x[1], x[0]))
        ranked_ids = [doc_id for doc_id, _ in ranked]
        return self.candidate_reranker.rerank(query, ranked_ids, collection, dataset=dataset)

    def process_without_threshold(self, query: str, collection: Any, dataset: str = "test") -> Optional[List[str]]:
        return self.process(query, collection, dataset=dataset)

    def calculate_similarity(self, query: str, collection: Any, target_paper_id: str, dataset: str = "test") -> float:
        return 1.0
