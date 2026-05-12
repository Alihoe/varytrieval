import re
import unicodedata
from typing import Dict, List, Any, Optional
from .base_component import BaseComponent
from src.utils.candidate_reranker import ComponentCandidateReranker


class _TrieNode:
    __slots__ = ("children", "titles")

    def __init__(self):
        self.children = {}
        self.titles = []


class TitleMatcher(BaseComponent):
    STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into", "is",
        "it", "of", "on", "or", "that", "the", "to", "was", "were", "with"
    }
    TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
    MIN_TITLE_TOKENS = 3
    AMBIGUITY_LIMIT = 5
    # When the query contains a short title substring that happens to be an actual paper title,
    # we can get a high-confidence but wrong match (e.g., the query is actually referring to a
    # longer title that contains the short phrase with minor token differences). For these cases,
    # we expand candidates using a cheap token-overlap lookup over title tokens (excluding very
    # common tokens), and let the candidate reranker pick the best one.
    SHORT_MATCH_SIGNAL_THRESHOLD = 6
    OVERLAP_MIN_SHARED_TOKENS = 8
    OVERLAP_MIN_RATIO = 0.70
    OVERLAP_MAX_TITLE_KEYS = 25
    OVERLAP_MAX_TOKEN_DF = 2500

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.root = _TrieNode()
        self.title_to_ids: Dict[str, List[str]] = {}
        self.title_display_names: Dict[str, str] = {}
        self.title_token_len: Dict[str, int] = {}
        self.title_signal_len: Dict[str, int] = {}
        # Token -> list of title_keys for overlap-based candidate expansion.
        # We cap very common tokens (df > OVERLAP_MAX_TOKEN_DF) to avoid huge postings.
        self.token_to_titles: Dict[str, List[str]] = {}
        self._too_common_tokens: set[str] = set()
        self.query_debug: Dict[str, Dict[str, Any]] = {}
        self.candidate_reranker = ComponentCandidateReranker(
            config,
            config.get("components", {}).get("title_matcher", {}),
            "title_matcher",
        )

    def _normalize_tokens(self, text: str) -> List[str]:
        norm = unicodedata.normalize("NFKC", str(text).lower())
        return self.TOKEN_PATTERN.findall(norm)

    def _signal_len(self, tokens: List[str]) -> int:
        return sum(1 for t in tokens if t not in self.STOPWORDS)

    def _insert(self, tokens: List[str], title_key: str):
        node = self.root
        for token in tokens:
            nxt = node.children.get(token)
            if nxt is None:
                nxt = _TrieNode()
                node.children[token] = nxt
            node = nxt
        node.titles.append(title_key)

    def set_collection(self, collection: Any):
        self.root = _TrieNode()
        self.title_to_ids = {}
        self.title_display_names = {}
        self.title_token_len = {}
        self.title_signal_len = {}
        self.token_to_titles = {}
        self._too_common_tokens = set()
        self.query_debug = {}

        for paper in collection:
            paper_id = paper.get("cord_uid")
            title = paper.get("title", "")
            if not paper_id or not title:
                continue
            tokens = self._normalize_tokens(title)
            if not tokens:
                continue
            key = " ".join(tokens)
            if key not in self.title_to_ids:
                self.title_to_ids[key] = [paper_id]
                self.title_display_names[key] = str(title)
                self.title_token_len[key] = len(tokens)
                self.title_signal_len[key] = self._signal_len(tokens)
                self._insert(tokens, key)

                # Build a capped token->titles index for overlap expansion.
                # Use unique non-stopword tokens per title to approximate document frequency.
                signal_tokens = {t for t in tokens if t not in self.STOPWORDS and not t.isdigit() and len(t) >= 3}
                for tok in signal_tokens:
                    if tok in self._too_common_tokens:
                        continue
                    postings = self.token_to_titles.get(tok)
                    if postings is None:
                        self.token_to_titles[tok] = [key]
                        continue
                    postings.append(key)
                    if len(postings) > self.OVERLAP_MAX_TOKEN_DF:
                        # Drop the postings list entirely to avoid memory/time blowups.
                        self.token_to_titles.pop(tok, None)
                        self._too_common_tokens.add(tok)
            else:
                self.title_to_ids[key].append(paper_id)

        self.candidate_reranker.set_collection(collection)

    def _expand_candidates_by_overlap(
        self,
        query_tokens: List[str],
        candidate_scores: Dict[str, int],
        detected_titles: List[Dict[str, Any]],
    ) -> None:
        """
        Expand candidate_scores in-place based on overlap between query signal tokens and title signal tokens.
        Intended only for "weak" exact matches (single short title), to avoid high-confidence false positives.
        """
        if not self.token_to_titles:
            return

        def _keep_overlap_token(t: str) -> bool:
            if not t or t in self.STOPWORDS or t in self._too_common_tokens:
                return False
            # Keep long-enough words and 4-digit years. Drop tiny tokens and most numbers.
            if t.isdigit():
                return len(t) == 4
            return len(t) >= 3

        query_signal_tokens = {t for t in query_tokens if _keep_overlap_token(t)}
        if not query_signal_tokens:
            return

        title_key_to_overlap: Dict[str, int] = {}
        for tok in query_signal_tokens:
            postings = self.token_to_titles.get(tok)
            if not postings:
                continue
            for title_key in postings:
                title_key_to_overlap[title_key] = title_key_to_overlap.get(title_key, 0) + 1

        if not title_key_to_overlap:
            return

        scored_title_keys: List[tuple[str, float, int]] = []
        for title_key, overlap in title_key_to_overlap.items():
            # Compute the denominator using the same token filter as the query.
            # This avoids penalizing titles for digit tokens (e.g. "2021") that we intentionally filter.
            title_tokens = title_key.split()
            filtered_len = sum(1 for t in title_tokens if _keep_overlap_token(t))
            if filtered_len <= 0:
                continue
            if overlap < self.OVERLAP_MIN_SHARED_TOKENS:
                continue
            ratio = overlap / float(filtered_len)
            if ratio < self.OVERLAP_MIN_RATIO:
                continue
            # Prefer longer, higher-overlap titles.
            score = ratio * 1000.0 + overlap + (filtered_len / 100.0)
            scored_title_keys.append((title_key, score, overlap))

        if not scored_title_keys:
            return

        scored_title_keys.sort(key=lambda item: (-item[1], item[0]))
        selected = scored_title_keys[: self.OVERLAP_MAX_TITLE_KEYS]

        # Add/boost candidate docs from selected overlap titles.
        for title_key, _, overlap in selected:
            matched_doc_ids = list(self.title_to_ids.get(title_key, []))
            if not matched_doc_ids:
                continue
            token_len = int(self.title_token_len.get(title_key, 0) or 0)
            sig_len = int(self.title_signal_len.get(title_key, 0) or 0)
            detected_titles.append(
                {
                    "detected_title": self.title_display_names.get(title_key, title_key),
                    "normalized_title": title_key,
                    "hit_count": 0,
                    "signal_len": sig_len,
                    "token_len": token_len,
                    "matched_doc_ids": matched_doc_ids,
                    "overlap_shared_tokens": overlap,
                    "overlap_ratio": overlap / float(sig_len) if sig_len else 0.0,
                }
            )
            # Make overlap-derived candidates outrank a short exact match, but keep them below long exact matches.
            overlap_score = 50_000 + overlap * 100 + token_len
            for paper_id in matched_doc_ids:
                prev = candidate_scores.get(paper_id)
                if prev is None or overlap_score > prev:
                    candidate_scores[paper_id] = overlap_score

    def _find_titles(self, query_tokens: List[str]) -> Dict[str, int]:
        found: Dict[str, int] = {}
        n = len(query_tokens)
        for i in range(n):
            node = self.root
            for j in range(i, n):
                node = node.children.get(query_tokens[j])
                if node is None:
                    break
                if node.titles:
                    for title_key in node.titles:
                        found[title_key] = found.get(title_key, 0) + 1
        return found

    def process(self, query: str, collection: Any, dataset: str = "test") -> Optional[List[str]]:
        active_query_id = str(getattr(self, "_active_query_id", "") or "")
        query_tokens = self._normalize_tokens(query)
        if not query_tokens or not self.title_to_ids:
            return None

        matched_titles = self._find_titles(query_tokens)
        if not matched_titles:
            return None

        candidate_scores: Dict[str, int] = {}
        detected_titles: List[Dict[str, Any]] = []
        best_match_signal_len = 0
        best_match_score = -1
        for title_key, hit_count in matched_titles.items():
            signal_len = self.title_signal_len.get(title_key, 0)
            token_len = self.title_token_len.get(title_key, 0)
            matched_doc_ids = list(self.title_to_ids.get(title_key, []))
            detected_titles.append(
                {
                    "detected_title": self.title_display_names.get(title_key, title_key),
                    "normalized_title": title_key,
                    "hit_count": hit_count,
                    "signal_len": signal_len,
                    "token_len": token_len,
                    "matched_doc_ids": matched_doc_ids,
                }
            )
            if signal_len < self.MIN_TITLE_TOKENS:
                continue
            score = token_len * 100 + hit_count
            if score > best_match_score:
                best_match_score = score
                best_match_signal_len = int(signal_len or 0)
            for paper_id in matched_doc_ids:
                prev = candidate_scores.get(paper_id)
                if prev is None or score > prev:
                    candidate_scores[paper_id] = score

        if active_query_id:
            self.query_debug[active_query_id] = {
                "detected_titles": detected_titles,
                "candidate_ids": sorted(candidate_scores.keys()),
                "candidate_scores": dict(sorted(candidate_scores.items())),
            }

        if not candidate_scores:
            return None

        # If we only found a single short-title candidate, expand candidates using token overlap.
        # This avoids wrong "generic phrase" matches like:
        #   query: "... Outbreak of SARS-CoV-2 infections, including COVID-19 vaccine breakthrough infections ..."
        #   matched title: "COVID-19 vaccine breakthrough infections"
        if len(candidate_scores) == 1 and best_match_signal_len and best_match_signal_len < self.SHORT_MATCH_SIGNAL_THRESHOLD:
            self._expand_candidates_by_overlap(query_tokens, candidate_scores, detected_titles)
            if active_query_id:
                dbg = self.query_debug.get(active_query_id, {})
                dbg["candidate_ids"] = sorted(candidate_scores.keys())
                dbg["candidate_scores"] = dict(sorted(candidate_scores.items()))
                dbg["overlap_expansion_applied"] = True

            # Overlap expansion can add multiple plausible candidates. Keep only the strongest few
            # to avoid tripping the global ambiguity guard (and to keep reranking cheap).
            if len(candidate_scores) > self.AMBIGUITY_LIMIT:
                ranked_items = sorted(candidate_scores.items(), key=lambda x: (-x[1], x[0]))[: self.AMBIGUITY_LIMIT]
                candidate_scores = dict(ranked_items)
                if active_query_id:
                    dbg = self.query_debug.get(active_query_id, {})
                    dbg["candidate_ids"] = sorted(candidate_scores.keys())
                    dbg["candidate_scores"] = dict(sorted(candidate_scores.items()))
                    dbg["overlap_expansion_truncated"] = True

        if len(candidate_scores) > self.AMBIGUITY_LIMIT:
            return None

        ranked = sorted(candidate_scores.items(), key=lambda x: (-x[1], x[0]))
        ranked_ids = [paper_id for paper_id, _ in ranked]
        return self.candidate_reranker.rerank(query, ranked_ids, collection, dataset=dataset)

    def process_without_threshold(self, query: str, collection: Any, dataset: str = "test") -> Optional[List[str]]:
        return self.process(query, collection, dataset=dataset)

    def calculate_similarity(self, query: str, collection: Any, target_paper_id: str, dataset: str = "test") -> float:
        return 1.0
