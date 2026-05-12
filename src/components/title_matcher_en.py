from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from src.utils.candidate_reranker import ComponentCandidateReranker

from .title_matcher import TitleMatcher


class TitleMatcherEn(TitleMatcher):
    """
    English-specific TitleMatcher placeholder.

    For now this is intentionally identical to `TitleMatcher` (no language changes yet),
    but it is registered as its own component so it can be configured and evaluated
    separately in the Sieve pipeline.
    """

    # Short-title blocklist seeded from SciWeb2026 EN train TitleMatcher false positives (2026-04-26 analysis).
    # These short titles are highly likely to appear as normal text and trigger high-confidence wrong matches.
    _SHORT_TITLE_BLOCKLIST_MAX_TOKENS = 6
    _SHORT_TITLE_BLOCKLIST_KEYS = {
        "severe covid 19",
        "airborne transmission of sars cov 2",
        "long haul covid",
        "variants of sars cov 2",
        "the blood brain barrier",
        "airborne transmission of covid 19",
        "myocarditis",
        "cape vulnerability index",
        "asymptomatic transmission of covid 19",
        "vitamin d and covid 19",
        "heart failure with reduced ejection fraction",
        "household transmission of sars cov 2",
        "myocarditis after covid 19 mrna vaccination",
        "sars cov 2 infection in children",
    }

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        component_cfg = (config or {}).get("components", {}).get("title_matcher_en", {}) or {}
        near_dup_cfg = component_cfg.get("near_duplicate_titles", {}) or {}
        self._near_dup_enabled = bool(near_dup_cfg.get("enabled", True))
        self._near_dup_jaccard_threshold = float(near_dup_cfg.get("jaccard_threshold", 0.88))
        self._near_dup_min_shared_tokens = int(near_dup_cfg.get("min_shared_tokens", 8))
        self._near_dup_max_token_df = int(near_dup_cfg.get("max_token_df", 2500))
        self._near_dup_max_len_diff = int(near_dup_cfg.get("max_token_len_diff", 4))
        # Title key -> set of doc_ids (pubkeys) considered near-duplicate siblings.
        self._near_dup_title_to_doc_ids: Dict[str, Set[str]] = {}

        # Re-bind the candidate reranker to its own config namespace.
        self.candidate_reranker = ComponentCandidateReranker(
            config,
            config.get("components", {}).get("title_matcher_en", {}),
            "title_matcher_en",
        )

    def set_collection(self, collection: Any):
        super().set_collection(collection)
        self._near_dup_title_to_doc_ids = {}
        if not self._near_dup_enabled or not self.title_to_ids:
            return

        # Build a lightweight near-duplicate title index once per collection.
        # Goal: group very similar titles (e.g., preprint vs journal wording variants) so exact matches
        # can expand candidates to include the sibling doc(s).
        title_keys = list(self.title_to_ids.keys())

        def _normalize_for_dup(tokens: List[str]) -> List[str]:
            # Canonicalize common COVID wording variants for duplicate detection only.
            out: List[str] = []
            i = 0
            while i < len(tokens):
                if i + 2 < len(tokens) and tokens[i] == "coronavirus" and tokens[i + 1] == "disease" and tokens[i + 2] == "2019":
                    out.extend(["covid", "19"])
                    i += 3
                    continue
                out.append(tokens[i])
                i += 1
            return out

        def _keep_signal_token(t: str) -> bool:
            if not t or t in self.STOPWORDS:
                return False
            if t.isdigit():
                return len(t) == 4
            return len(t) >= 3

        # Token document frequency over titles (for blocking very common tokens).
        token_df: Dict[str, int] = {}
        title_tokens: Dict[str, List[str]] = {}
        title_signal_sets: Dict[str, Set[str]] = {}
        title_token_sets: Dict[str, Set[str]] = {}
        for key in title_keys:
            toks = key.split()
            toks = _normalize_for_dup(toks)
            title_tokens[key] = toks
            tok_set = set(toks)
            title_token_sets[key] = tok_set
            sig = {t for t in tok_set if _keep_signal_token(t)}
            title_signal_sets[key] = sig
            for t in sig:
                token_df[t] = token_df.get(t, 0) + 1

        too_common = {t for t, c in token_df.items() if c > self._near_dup_max_token_df}

        postings: Dict[str, List[str]] = {}
        for key, sig in title_signal_sets.items():
            for t in sig:
                if t in too_common:
                    continue
                postings.setdefault(t, []).append(key)

        class _UF:
            __slots__ = ("p", "r")

            def __init__(self, n: int):
                self.p = list(range(n))
                self.r = [0] * n

            def find(self, x: int) -> int:
                while self.p[x] != x:
                    self.p[x] = self.p[self.p[x]]
                    x = self.p[x]
                return x

            def union(self, a: int, b: int) -> None:
                ra = self.find(a)
                rb = self.find(b)
                if ra == rb:
                    return
                if self.r[ra] < self.r[rb]:
                    self.p[ra] = rb
                elif self.r[ra] > self.r[rb]:
                    self.p[rb] = ra
                else:
                    self.p[rb] = ra
                    self.r[ra] += 1

        key_to_idx = {k: i for i, k in enumerate(title_keys)}
        uf = _UF(len(title_keys))

        # Candidate generation via shared signal tokens.
        for key in title_keys:
            sig = title_signal_sets.get(key) or set()
            if not sig:
                continue
            overlap_counts: Dict[str, int] = {}
            for t in sig:
                if t in too_common:
                    continue
                for other in postings.get(t, []):
                    if other == key:
                        continue
                    overlap_counts[other] = overlap_counts.get(other, 0) + 1

            if not overlap_counts:
                continue

            a_set = title_token_sets.get(key) or set()
            a_len = len(title_tokens.get(key) or [])
            for other, shared in overlap_counts.items():
                if shared < self._near_dup_min_shared_tokens:
                    continue
                b_len = len(title_tokens.get(other) or [])
                if abs(a_len - b_len) > self._near_dup_max_len_diff:
                    continue
                b_set = title_token_sets.get(other) or set()
                if not a_set or not b_set:
                    continue
                j = len(a_set & b_set) / float(len(a_set | b_set))
                if j >= self._near_dup_jaccard_threshold:
                    uf.union(key_to_idx[key], key_to_idx[other])

        # Build cluster doc-id unions per title key.
        root_to_doc_ids: Dict[int, Set[str]] = {}
        root_to_title_keys: Dict[int, List[str]] = {}
        for key in title_keys:
            idx = key_to_idx[key]
            root = uf.find(idx)
            root_to_title_keys.setdefault(root, []).append(key)
            for doc_id in self.title_to_ids.get(key, []):
                root_to_doc_ids.setdefault(root, set()).add(str(doc_id))

        for root, keys in root_to_title_keys.items():
            if len(keys) <= 1:
                continue
            doc_ids = root_to_doc_ids.get(root) or set()
            if len(doc_ids) <= 1:
                continue
            for key in keys:
                self._near_dup_title_to_doc_ids[key] = set(doc_ids)

    def process(self, query: str, collection: Any, dataset: str = "test") -> Optional[List[str]]:
        """
        Same as `TitleMatcher.process()`, but skips a small set of known-bad short titles
        observed as false positives on SciWeb2026 EN train.
        """
        active_query_id = str(getattr(self, "_active_query_id", "") or "")
        query_tokens = self._normalize_tokens(query)
        if not query_tokens or not self.title_to_ids:
            return None

        matched_titles = self._find_titles(query_tokens)
        if not matched_titles:
            return None

        candidate_scores: Dict[str, int] = {}
        detected_titles: List[Dict[str, Any]] = []
        blocked_titles: List[Dict[str, Any]] = []
        best_match_signal_len = 0
        best_match_score = -1
        for title_key, hit_count in matched_titles.items():
            signal_len = self.title_signal_len.get(title_key, 0)
            token_len = self.title_token_len.get(title_key, 0)
            matched_doc_ids = list(self.title_to_ids.get(title_key, []))

            # Expand with near-duplicate siblings (e.g., preprint vs journal variants).
            sibs = self._near_dup_title_to_doc_ids.get(title_key)
            if sibs:
                seen = {str(x) for x in matched_doc_ids}
                for doc_id in sibs:
                    if doc_id not in seen:
                        matched_doc_ids.append(doc_id)
                        seen.add(doc_id)

            if (
                token_len
                and int(token_len) <= self._SHORT_TITLE_BLOCKLIST_MAX_TOKENS
                and title_key in self._SHORT_TITLE_BLOCKLIST_KEYS
            ):
                blocked_titles.append(
                    {
                        "blocked_title": self.title_display_names.get(title_key, title_key),
                        "normalized_title": title_key,
                        "hit_count": hit_count,
                        "signal_len": signal_len,
                        "token_len": token_len,
                        "matched_doc_ids": matched_doc_ids,
                        "reason": "train_fp_short_title_blocklist",
                    }
                )
                continue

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
                "blocked_titles": blocked_titles,
                "candidate_ids": sorted(candidate_scores.keys()),
                "candidate_scores": dict(sorted(candidate_scores.items())),
            }

        if not candidate_scores:
            return None

        # If we only found a single short-title candidate, expand candidates using token overlap.
        # This avoids wrong "generic phrase" matches like:
        #   query: "... Outbreak of SARS-CoV-2 infections, including COVID-19 vaccine breakthrough infections ..."
        #   matched title: "COVID-19 vaccine breakthrough infections"
        if (
            len(candidate_scores) == 1
            and best_match_signal_len
            and best_match_signal_len < self.SHORT_MATCH_SIGNAL_THRESHOLD
        ):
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
