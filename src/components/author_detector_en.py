from __future__ import annotations

from collections import Counter
import html
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any, Dict, List, Set, Tuple

from src.utils.candidate_reranker import ComponentCandidateReranker

from .author_detector import AuthorDetector, _TrieNode


class AuthorDetectorEn(AuthorDetector):
    """
    English-specific AuthorDetector placeholder.

    For now this is intentionally identical to `AuthorDetector`, but it is registered
    as its own component so it can be configured and evaluated separately in the
    Sieve pipeline.
    """

    AFFILIATION_START_TOKENS = {
        "academy", "association", "centre", "center", "clinic", "college", "corporation", "department",
        "division", "faculty", "foundation", "hospital", "institute", "laboratory", "lab", "programme",
        "program", "school", "society", "team", "ugct", "university", "unit",
    }
    AFFILIATION_LEAD_PREFIXES = (
        "academy of ",
        "center for ",
        "centre for ",
        "college of ",
        "department of ",
        "departments of ",
        "division of ",
        "faculty of ",
        "from ",
        "from the ",
        "hospital ",
        "institute of ",
        "school of ",
        "section of ",
        "sections of ",
        "team ",
        "university ",
        "unit of ",
    )
    BLOCKED_SURNAMES = AuthorDetector.BLOCKED_SURNAMES.union(
        {
            "cardiology",
            "charite",
            "corona",
            "epidemiology",
            "immunology",
            "microbiology",
            "moderna",
            "neurology",
            "psychiatry",
            "therapeutics",
            "virology",
        }
    )
    NON_NAME_COMMON_WORDS = AuthorDetector.NON_NAME_COMMON_WORDS.union(
        {
            "cardiology",
            "charite",
            "corona",
            "epidemiology",
            "immunology",
            "microbiology",
            "moderna",
            "neurology",
            "psychiatry",
            "therapeutics",
            "virology",
        }
    )
    CUSTOM_STOP_WORDS = AuthorDetector.CUSTOM_STOP_WORDS.union(
        {
            "biomedical research",
            "biomedical sciences",
            "cancer center",
            "cancer research",
            "clinical research",
            "computer science",
            "critical care medicine",
            "data science",
            "emergency medicine",
            "global health",
            "health sciences",
            "internal medicine",
            "medical center",
            "medical oncology",
            "medical school",
            "medical sciences",
            "medical university",
            "molecular medicine",
            "public health",
            "research center",
            "research centre",
            "research institute",
            "research unit",
            "science institute",
            "university hospital",
            "university medical center",
        }
    )
    AFFILIATION_BLACKLIST = AuthorDetector.AFFILIATION_BLACKLIST.union({"charite"})
    COMMENTARY_ATTRIBUTION_VERBS = {
        "analyzed",
        "analysed",
        "analyzes",
        "analyses",
        "analyzing",
        "analysing",
        "comment",
        "commented",
        "comments",
        "commenting",
        "looked",
        "opined",
        "opines",
        "opining",
        "re analyzed",
        "re analysed",
        "reanalyzed",
        "reanalysed",
        "reanalyzes",
        "reanalyses",
        "reanalyzing",
        "reanalysing",
        "react",
        "reacted",
        "reacts",
        "reexamined",
        "reexamines",
        "reexamining",
        "revisited",
        "revisits",
        "revisiting",
        "remark",
        "remarked",
        "remarks",
        "respond",
        "responded",
        "responds",
        "weighed",
        "weighing",
        "weighs",
    }
    COMMENTARY_REFERENCE_TOKENS = {
        "analysis",
        "claims",
        "data",
        "article",
        "findings",
        "paper",
        "post",
        "preprint",
        "report",
        "results",
        "study",
        "team",
        "thread",
        "work",
    }
    STATE_REGION_CODES = {
        "ab", "ak", "al", "ar", "az", "bc", "ca", "co", "ct", "dc", "de", "fl", "ga", "hi", "ia",
        "id", "il", "in", "ks", "ky", "la", "ma", "mb", "md", "me", "mi", "mn", "mo", "ms", "mt",
        "nb", "nc", "nd", "ne", "nh", "nj", "nl", "nm", "ns", "nt", "nv", "ny", "oh", "ok", "on",
        "or", "pa", "pe", "pr", "qc", "ri", "sc", "sd", "sk", "tn", "tx", "ut", "va", "vt", "wa",
        "wi", "wv", "wy", "yt",
    }
    AFFILIATION_ENTITY_TOKENS = {
        "biosciences", "center", "centre", "college", "corp", "corporation", "department", "division",
        "hospital", "inc", "institute", "journal", "lab", "laboratory", "llc", "ltd", "medicine",
        "program", "programme", "school", "science", "sciences", "team", "university",
    }
    INSTITUTION_FULL_NAME_TOKENS = AFFILIATION_START_TOKENS.union(
        {
            "institutet",
            "universita",
            "universitat",
            "universite",
            "universitet",
        }
    )
    PUBLICATION_FULL_NAME_TOKENS = {
        "academic",
        "academy",
        "affairs",
        "analysis",
        "archives",
        "association",
        "bulletin",
        "journal",
        "journals",
        "magazine",
        "periodical",
        "press",
        "proceedings",
        "publisher",
        "publishing",
        "record",
        "report",
        "reports",
        "review",
        "reviews",
        "society",
    }
    DOMAIN_FULL_NAME_TOKENS = {
        "disease",
        "diseases",
        "infectious",
        "paediatric",
        "pediatric",
    }
    BIOGRAPHICAL_ROLE_TOKENS = {
        "academic",
        "advisor",
        "chair",
        "chief",
        "clinician",
        "consultant",
        "dean",
        "director",
        "doctor",
        "economist",
        "epidemiologist",
        "executive",
        "founder",
        "government",
        "head",
        "leader",
        "medicine",
        "member",
        "minister",
        "officer",
        "official",
        "physician",
        "president",
        "prof",
        "professor",
        "researcher",
        "scientist",
        "spokesperson",
    }
    BIOGRAPHICAL_VERB_TOKENS = {
        "has",
        "have",
        "had",
        "is",
        "are",
        "was",
        "were",
        "works",
        "worked",
        "working",
        "serves",
        "served",
        "serving",
        "holds",
        "held",
        "holding",
        "possesses",
        "possessed",
        "possessing",
        "occupies",
        "occupied",
        "occupying",
    }
    CLAUSAL_SUBJECT_TOKENS = {
        "it",
        "that",
        "this",
        "which",
    }
    EDITORIAL_ROLE_PREFIXES = (
        "associate editor",
        "editor",
        "editor in chief",
    )
    ADDRESS_CONNECTOR_TOKENS = {
        "de", "del", "der", "des", "di", "du", "fur", "für", "la", "le", "of", "und", "y",
    }
    WEAK_CUE_INITIAL_SURNAME_MAX_GAP = 6
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.candidate_reranker = ComponentCandidateReranker(
            config,
            config.get("components", {}).get("author_detector_en", {}),
            "author_detector_en",
        )
        self.near_miss_full_variants_by_suffix: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
        self.compact_full_variants_by_form: Dict[str, Set[str]] = {}
        self.compact_full_variant_equivalents: Dict[str, Set[str]] = {}

    def _normalize_text(self, text: str) -> str:
        norm = str(text).lower()
        norm = norm.replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'")
        norm = norm.replace("\u2010", "-").replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
        norm = (
            norm.replace("Ã£Â¸", "o")
            .replace("Ã£Ëœ", "o")
            .replace("Ã£Â¶", "o")
            .replace("Ã£â€“", "o")
            .replace("Ã£Â¤", "a")
            .replace("Ã£â€ž", "a")
            .replace("Ã£Â¼", "u")
            .replace("Ã£Å“", "u")
            .replace("Ã£Â¦", "ae")
            .replace("Ã£â€ ", "ae")
            .replace("Ã¥â€œ", "oe")
            .replace("Ã¥â€™", "oe")
            .replace("Ã£Ã¿", "ss")
        )
        norm = norm.translate(self.SPECIAL_CHAR_TRANSLITERATIONS)
        norm = unicodedata.normalize("NFKD", norm)
        norm = norm.encode("ascii", "ignore").decode("ascii")
        norm = self.NON_WORD_PATTERN.sub(" ", norm)
        return self.MULTISPACE_PATTERN.sub(" ", norm).strip()

    def _is_commentary_attribution_context(self, query_tokens: List[str], surname_idx: int | None) -> bool:
        if surname_idx is None or surname_idx + 1 >= len(query_tokens):
            return False

        window = query_tokens[surname_idx + 1:surname_idx + 7]
        if not window:
            return False

        verb_window = window
        if len(window) >= 2 and window[0] == "re" and window[1] in {
            "analyzed", "analysed", "analyzes", "analyses", "analyzing", "analysing",
            "examined", "examines", "examining",
            "visited", "visits", "visiting",
        }:
            verb_window = [f"re{window[1]}"] + window[2:]

        if verb_window[0] not in self.COMMENTARY_ATTRIBUTION_VERBS:
            return False

        if "here" in verb_window or "thread" in verb_window or "post" in verb_window:
            return True

        for idx, tok in enumerate(verb_window[:-1]):
            if tok in {"on", "about", "regarding"} and verb_window[idx + 1] in self.COMMENTARY_REFERENCE_TOKENS:
                return True
            if tok == "at" and verb_window[idx + 1] in {"data", "results", "study", "work"}:
                return True

        if any(tok in self.COMMENTARY_REFERENCE_TOKENS for tok in verb_window[1:]):
            return True

        if "looked" in verb_window and "at" in verb_window:
            return True

        return False

    def _is_social_handle_variant_match(self, query: str, variant: str) -> bool:
        variant_toks = self._tokens(variant)
        if len(variant_toks) < 2:
            return False

        for match in re.finditer(r"(?i)@([A-Za-z0-9]+(?:[_\-.]+[A-Za-z0-9]+)*)", str(query or "")):
            handle_toks = self._tokens(match.group(1))
            if len(handle_toks) < len(variant_toks):
                continue
            for idx in range(len(handle_toks) - len(variant_toks) + 1):
                if handle_toks[idx:idx + len(variant_toks)] == variant_toks:
                    return True
        return False

    def _is_single_token_social_handle_fragment(self, query: str, variant: str) -> bool:
        variant_toks = self._tokens(variant)
        if len(variant_toks) != 1:
            return False

        token = variant_toks[0]
        for match in re.finditer(r"(?i)@([A-Za-z0-9]+(?:[_\-.]+[A-Za-z0-9]+)*)", str(query or "")):
            handle_toks = self._tokens(match.group(1))
            if len(handle_toks) < 2:
                continue
            if token in handle_toks:
                return True
        return False

    def _is_handle_terminal_surname_author_verb_context(self, query: str, surname: str) -> bool:
        if not surname:
            return False
        q = str(query or "")
        for match in re.finditer(r"(?i)@([A-Za-z0-9]+(?:[_\-.]+[A-Za-z0-9]+)*)", q):
            handle_toks = self._tokens(match.group(1))
            if len(handle_toks) < 2 or handle_toks[-1] != surname:
                continue
            tail_toks = self._tokens(q[match.end():match.end() + 32])
            if tail_toks and tail_toks[0] in self.AUTHOR_REFERENCE_VERBS:
                return True
        return False

    def _is_greeting_handle_fragment_match(self, query: str, variant: str) -> bool:
        variant_toks = self._tokens(variant)
        if len(variant_toks) < 2:
            return False

        for match in re.finditer(r"(?i)\b(hi|hello|hey|dear)\s+@([A-Za-z0-9]+(?:[_\-.]+[A-Za-z0-9]+)*)", str(query or "")):
            greeting = self._normalize_text(match.group(1))
            handle_toks = self._tokens(match.group(2))
            combined_toks = [greeting] + handle_toks
            if len(combined_toks) < len(variant_toks):
                continue
            for idx in range(len(combined_toks) - len(variant_toks) + 1):
                if combined_toks[idx:idx + len(variant_toks)] == variant_toks:
                    return True
        return False

    def _is_adjacent_handle_title_surname_context(
        self,
        query: str,
        surname: str,
        cue_phrase: str | None,
    ) -> bool:
        if cue_phrase not in {"dr ", "prof", "professor"}:
            return False

        cue_toks = self._tokens(cue_phrase)
        if not cue_toks:
            return False

        pattern = re.compile(
            r"(?i)@([A-Za-z0-9]+(?:[_\-.]+[A-Za-z0-9]+)*)\s+@([A-Za-z0-9]+(?:[_\-.]+[A-Za-z0-9]+)*)"
        )
        for match in pattern.finditer(str(query or "")):
            left_toks = self._tokens(match.group(1))
            right_toks = self._tokens(match.group(2))
            if len(left_toks) < len(cue_toks) or not right_toks:
                continue
            if left_toks[-len(cue_toks):] != cue_toks:
                continue
            if surname in right_toks:
                return True
        return False

    def _is_handle_prefixed_title_context(self, query: str, surname: str, cue_phrase: str | None) -> bool:
        if cue_phrase not in {"dr ", "prof", "professor"}:
            return False
        title_pattern = {
            "dr ": r"dr\.?",
            "prof": r"prof\.?",
            "professor": r"professor",
        }[cue_phrase]
        handle_pattern = r"@[A-Za-z0-9]+(?:[_\-.]+[A-Za-z0-9]+)*"
        pattern = rf"(?i){handle_pattern}\s+{title_pattern}\s+{re.escape(surname)}\b"
        return re.search(pattern, str(query or "")) is not None

    def _is_titled_longer_name_with_lab_context(
        self,
        query_tokens: List[str],
        surname_idx: int | None,
        cue_phrase: str | None,
    ) -> bool:
        if cue_phrase not in {"dr ", "prof", "professor"} or surname_idx is None:
            return False
        tail = query_tokens[surname_idx + 1:surname_idx + 5]
        if len(tail) < 3:
            return False

        name_like = []
        for tok in tail:
            if tok in self.INSTITUTION_FOLLOWERS:
                break
            if len(tok) >= 2 and tok.isalpha() and tok not in self.STOP_WORDS:
                name_like.append(tok)
            else:
                break
        follower_idx = surname_idx + 1 + len(name_like)
        follower = query_tokens[follower_idx] if follower_idx < len(query_tokens) else None
        return len(name_like) >= 2 and follower in self.INSTITUTION_FOLLOWERS

    def _has_adjacent_full_name_context(self, query_tokens: List[str], surname_idx: int | None) -> bool:
        if surname_idx is None:
            return False
        for width in (2, 3):
            start = surname_idx - width + 1
            if start < 0:
                continue
            candidate = " ".join(query_tokens[start:surname_idx + 1])
            if self.variant_type.get(candidate) == "full":
                return True
        return False

    def _has_preceding_author_like_coordination(self, query_tokens: List[str], surname_idx: int | None) -> bool:
        if surname_idx is None or surname_idx < 2:
            return False
        if query_tokens[surname_idx - 1] not in self.AUTHOR_LIST_JOINERS:
            return False

        leader_idx = surname_idx - 2
        if self.variant_type.get(query_tokens[leader_idx]) == "surname":
            return True

        for width in (2, 3):
            start = leader_idx - width + 1
            if start < 0:
                continue
            candidate = " ".join(query_tokens[start:leader_idx + 1])
            if self.variant_type.get(candidate) == "full":
                return True
        return False

    def _has_definite_article_before_single_token_variant(self, query_tokens: List[str], variant: str) -> bool:
        variant_tokens = self._tokens(variant)
        if len(variant_tokens) != 1:
            return False

        target = variant_tokens[0]
        for idx in range(1, len(query_tokens)):
            if query_tokens[idx] == target and query_tokens[idx - 1] == "the":
                return True
        return False

    def _is_bracketed_bare_name_match(self, query: str, variant: str) -> bool:
        variant_toks = self._tokens(variant)
        if not variant_toks:
            return False

        for match in re.finditer(r"\[([^\[\]]+)\]", str(query or "")):
            bracket_toks = self._tokens(match.group(1))
            if len(bracket_toks) < len(variant_toks):
                continue
            for idx in range(len(bracket_toks) - len(variant_toks) + 1):
                if bracket_toks[idx:idx + len(variant_toks)] == variant_toks:
                    return True
        return False

    def _is_coauthor_context(self, query_tokens: List[str], surname_idx: int | None) -> bool:
        if surname_idx is None:
            return False
        prev_token = query_tokens[surname_idx - 1] if surname_idx - 1 >= 0 else None
        prev_prev_token = query_tokens[surname_idx - 2] if surname_idx - 2 >= 0 else None
        return prev_token == "author" and prev_prev_token == "co"

    def _cue_phrases_for_extracted_variant(self, query: str, variant: str) -> Set[str]:
        q = str(query or "")
        if not q or not self.variant_to_papers:
            return set()

        matched_cues: Set[str] = set()
        normalized_variant = self._normalize_text(variant)
        for cue_phrase in self.CUE_PHRASES:
            cue_pattern = re.compile(rf"(?i)\b{re.escape(cue_phrase.strip())}\b")
            for match in cue_pattern.finditer(q):
                tail = q[match.end(): match.end() + 80]
                raw_tokens = [tok for tok in self.RAW_NAME_TOKEN_PATTERN.findall(tail) if tok]
                while raw_tokens and raw_tokens[0].lower() in self.AUTHOR_PREFIX_SKIP_TOKENS:
                    raw_tokens.pop(0)
                if len(raw_tokens) < 2:
                    continue

                first_forms = self._raw_name_forms(raw_tokens[0])
                last_forms = self._raw_name_forms(raw_tokens[1])
                if normalized_variant in last_forms and normalized_variant in self.variant_to_papers:
                    matched_cues.add(cue_phrase)
                    continue
                for first_form in first_forms:
                    for last_form in last_forms:
                        combined_forward = f"{first_form} {last_form}"
                        if combined_forward == normalized_variant and normalized_variant in self.variant_to_papers:
                            matched_cues.add(cue_phrase)
                            break
                    if cue_phrase in matched_cues:
                        break
                if matched_cues and cue_phrase in matched_cues:
                    break

        return matched_cues

    def _is_secondary_token_after_title_cue(self, query: str, variant: str, cue_phrase: str | None) -> bool:
        if cue_phrase not in {"dr ", "prof", "professor"}:
            return False

        q = str(query or "")
        if not q:
            return False

        normalized_variant = self._normalize_text(variant)
        cue_regex = re.compile(rf"(?i)\b{re.escape(cue_phrase.strip())}\b")
        for match in cue_regex.finditer(q):
            tail = q[match.end(): match.end() + 80]
            raw_tokens = [tok for tok in self.RAW_NAME_TOKEN_PATTERN.findall(tail) if tok]
            if len(raw_tokens) < 2:
                continue
            first_forms = self._raw_name_forms(raw_tokens[0])
            second_forms = self._raw_name_forms(raw_tokens[1])
            if normalized_variant in second_forms and normalized_variant not in first_forms:
                return True
        return False

    def _extract_titled_name_variants(self, query: str) -> Set[str]:
        q = str(query or "")
        if not q or not self.variant_to_papers:
            return set()

        extracted: Set[str] = set()
        title_regex = re.compile(r"(?i)\b(dr\.?|prof\.?|professor)\b")
        for match in title_regex.finditer(q):
            tail = q[match.end(): match.end() + 80]
            raw_tokens = [tok for tok in self.RAW_NAME_TOKEN_PATTERN.findall(tail) if tok]
            if len(raw_tokens) < 2:
                continue

            name_tokens: List[str] = []
            for raw_tok in raw_tokens[:4]:
                norm_toks = self._tokens(raw_tok)
                if not norm_toks:
                    break
                if len(norm_toks) == 2 and norm_toks[1] == "s":
                    if not name_tokens and len(norm_toks[0]) >= 2:
                        name_tokens.append(norm_toks[0])
                    break
                if norm_toks == ["s"] and name_tokens:
                    break
                if any(tok in self.STOP_WORDS or tok in self.INSTITUTION_FOLLOWERS for tok in norm_toks):
                    break
                name_tokens.extend(norm_toks)
                if len(name_tokens) >= 4:
                    break
            if len(name_tokens) < 2:
                continue

            surname = name_tokens[-1]
            given = name_tokens[:-1]
            candidates = {
                " ".join(given + [surname]),
                " ".join([surname] + given),
            }
            initials = [tok[0] for tok in given if tok]
            if initials:
                candidates.add(f"{initials[0]} {surname}")
                candidates.add(f"{surname} {initials[0]}")
                if len(initials) > 1:
                    initial_form = " ".join(initials)
                    candidates.add(f"{initial_form} {surname}")
                    candidates.add(f"{surname} {initial_form}")

            for candidate in candidates:
                if candidate in self.variant_to_papers:
                    extracted.add(candidate)

        return extracted

    def _extract_titled_possessive_surname_backoff_variants(self, query: str) -> Set[str]:
        # Compatibility no-op for stale call sites after rollback of the
        # broader titled possessive surname recovery path.
        return set()

    def _is_possessive_fragment_full_match(self, query: str, variant: str) -> bool:
        toks = str(variant or "").strip().split()
        if len(toks) != 2 or toks[1] != "s":
            return False
        stem = toks[0]
        pattern = rf"(?i)\b{re.escape(stem)}(?:['\u2018\u2019\u02bc\u02bb\u2032`´]|[^\w\s])s\b"
        return re.search(pattern, str(query or "")) is not None

    def _is_incomplete_titled_name_fragment(self, query: str, variant: str) -> bool:
        if self.variant_type.get(variant) != "full":
            return False
        variant_toks = self._tokens(variant)
        if len(variant_toks) < 2:
            return False

        q = str(query or "")
        if not q:
            return False

        title_regex = re.compile(r"(?i)\b(dr\.?|prof\.?|professor)\b")
        for match in title_regex.finditer(q):
            tail = q[match.end(): match.end() + 80]
            raw_tokens = [tok for tok in self.RAW_NAME_TOKEN_PATTERN.findall(tail) if tok]
            name_tokens: List[str] = []
            for raw_tok in raw_tokens[:4]:
                norm_toks = self._tokens(raw_tok)
                if not norm_toks:
                    break
                if any(tok in self.STOP_WORDS or tok in self.INSTITUTION_FOLLOWERS for tok in norm_toks):
                    break
                name_tokens.extend(norm_toks)
                if len(name_tokens) >= len(variant_toks) + 1:
                    break
            if len(name_tokens) <= len(variant_toks):
                continue
            if name_tokens[:len(variant_toks)] == variant_toks:
                return True
        return False

    def _is_titled_possessive_fragment_full_match(self, query_tokens: List[str], variant: str) -> bool:
        if self.variant_type.get(variant) != "full":
            return False
        variant_toks = self._tokens(variant)
        if len(variant_toks) != 2 or variant_toks[1] != "s":
            return False

        stem = variant_toks[0]
        title_tokens = {"dr", "prof", "professor"}
        for idx in range(1, len(query_tokens) - 1):
            if query_tokens[idx:idx + 2] != [stem, "s"]:
                continue
            if query_tokens[idx - 1] not in title_tokens:
                continue
            next_token = query_tokens[idx + 2] if idx + 2 < len(query_tokens) else None
            if not next_token:
                return True
            if len(next_token) == 1 and next_token.isalpha():
                continue
            if self.variant_type.get(next_token) == "surname":
                continue
            return True
        return False

    def _is_incomplete_leading_full_name_fragment(self, query_tokens: List[str], variant: str) -> bool:
        if self.variant_type.get(variant) != "full":
            return False
        variant_toks = self._tokens(variant)
        if len(variant_toks) != 2:
            return False

        for idx in range(len(query_tokens) - len(variant_toks) + 1):
            if query_tokens[idx:idx + len(variant_toks)] != variant_toks:
                continue

            continuation: List[str] = []
            substantive_tokens: List[str] = []
            substantive = 0
            pos = idx + len(variant_toks)
            while pos < len(query_tokens) and len(continuation) < 4:
                tok = query_tokens[pos]
                if tok in self.ADDRESS_CONNECTOR_TOKENS:
                    continuation.append(tok)
                    pos += 1
                    continue
                if (
                    len(tok) >= 2
                    and tok.isalpha()
                    and tok not in self.STOP_WORDS
                    and tok not in self.AUTHOR_REFERENCE_VERBS
                    and tok not in self.AUTHOR_WORK_FOLLOWERS
                    and tok not in self.INSTITUTION_FOLLOWERS
                ):
                    continuation.append(tok)
                    substantive_tokens.append(tok)
                    substantive += 1
                    pos += 1
                    continue
                break

            next_token = query_tokens[pos] if pos < len(query_tokens) else None
            prev_token = query_tokens[idx - 1] if idx - 1 >= 0 else None
            has_connector_led_tail = bool(continuation) and continuation[0] in self.ADDRESS_CONNECTOR_TOKENS
            continuation_is_name_like = bool(substantive_tokens) and (
                has_connector_led_tail
                or self.variant_type.get(substantive_tokens[-1]) == "surname"
            )
            if substantive >= 1 and has_connector_led_tail:
                return True
            if substantive >= 2 and (
                continuation_is_name_like
                or prev_token in {"by", "of", "courtesy"}
            ):
                return True
            if (
                substantive >= 1
                and (
                    continuation_is_name_like
                    or prev_token in {"by", "of", "courtesy"}
                )
                and next_token == "et"
                and pos + 1 < len(query_tokens)
                and query_tokens[pos + 1] == "al"
            ):
                return True
        return False

    def _is_truncated_full_name_fragment(self, query_tokens: List[str], variant: str) -> bool:
        variant_toks = self._tokens(variant)
        if len(variant_toks) != 2:
            return False
        a, b = variant_toks
        if len(a) != 1 and len(b) != 1:
            return False

        for idx in range(len(query_tokens) - 1):
            if query_tokens[idx:idx + 2] != variant_toks:
                continue
            next_token = query_tokens[idx + 2] if idx + 2 < len(query_tokens) else None
            prev_token = query_tokens[idx - 1] if idx - 1 >= 0 else None
            if prev_token and len(prev_token) == 1 and prev_token.isalpha():
                return True
            if next_token and len(next_token) == 1 and next_token.isalpha():
                return True
            if next_token and len(next_token) >= 2 and next_token.isalpha():
                return True
            if prev_token and len(prev_token) >= 2 and prev_token.isalpha():
                return True
        return False

    def _has_following_name_token_after_surname(
        self,
        query_tokens: List[str],
        surname_idx: int | None,
    ) -> bool:
        if surname_idx is None or surname_idx + 1 >= len(query_tokens):
            return False

        next_token = query_tokens[surname_idx + 1]
        if (
            len(next_token) < 2
            or not next_token.isalpha()
            or next_token in self.AUTHOR_LIST_JOINERS
            or next_token in self.AUTHOR_REFERENCE_VERBS
            or next_token in self.AUTHOR_WORK_FOLLOWERS
            or next_token in self.INSTITUTION_FOLLOWERS
            or next_token in self.STOP_WORDS
        ):
            return False
        return True

    def _is_source_study_context_for_full_variant(
        self,
        query_tokens: List[str],
        variant: str,
    ) -> bool:
        variant_toks = self._tokens(variant)
        if len(variant_toks) != 2:
            return False

        for idx in range(len(query_tokens) - len(variant_toks) + 1):
            if query_tokens[idx:idx + len(variant_toks)] != variant_toks:
                continue
            prev_token = query_tokens[idx - 1] if idx - 1 >= 0 else None
            next_token = query_tokens[idx + len(variant_toks)] if idx + len(variant_toks) < len(query_tokens) else None
            next_next_token = (
                query_tokens[idx + len(variant_toks) + 1]
                if idx + len(variant_toks) + 1 < len(query_tokens)
                else None
            )

            if prev_token in {"new", "latest", "recent"} and next_token in self.AUTHOR_WORK_FOLLOWERS:
                return True
            if next_token in self.journal_names or (next_token == "affairs" and variant_toks[1] == "health"):
                return True
            if next_token in self.AUTHOR_WORK_FOLLOWERS and prev_token in {"a", "an", "the", "new", "latest", "recent"}:
                return True
            if next_token in {"journal", "magazine"}:
                return True
            if next_token in self.AUTHOR_WORK_FOLLOWERS and next_next_token in {"on", "about", "of"}:
                return True
        return False

    def _is_institution_like_full_variant(self, variant: str) -> bool:
        variant_toks = self._tokens(variant)
        if len(variant_toks) < 2:
            return False
        if variant_toks[0] in self.INSTITUTION_FULL_NAME_TOKENS:
            return True
        if variant_toks[-1] in self.INSTITUTION_FULL_NAME_TOKENS:
            return True
        if any(tok in self.INSTITUTION_FULL_NAME_TOKENS for tok in variant_toks):
            return True
        return False

    def _is_publication_like_full_variant(self, variant: str) -> bool:
        variant_toks = self._tokens(variant)
        if len(variant_toks) < 2:
            return False
        if any(tok in self.PUBLICATION_FULL_NAME_TOKENS for tok in variant_toks):
            return True
        if len(variant_toks) >= 2 and all(tok in self.DOMAIN_FULL_NAME_TOKENS for tok in variant_toks):
            return True
        return False

    def _is_source_metadata_context_for_full_variant(self, query: str, query_tokens: List[str], variant: str) -> bool:
        if self.variant_type.get(variant) != "full":
            return False
        if "|" not in str(query or ""):
            return False
        if self._is_publication_like_full_variant(variant):
            return True

        variant_toks = self._tokens(variant)
        if len(variant_toks) < 2:
            return False
        for idx in range(len(query_tokens) - len(variant_toks) + 1):
            if query_tokens[idx:idx + len(variant_toks)] != variant_toks:
                continue
            window = query_tokens[max(0, idx - 3):min(len(query_tokens), idx + len(variant_toks) + 4)]
            if any(tok in self.PUBLICATION_FULL_NAME_TOKENS for tok in window):
                return True
        return False

    def _is_biographical_appositive_context(self, query_tokens: List[str], variant: str) -> bool:
        if self.variant_type.get(variant) != "full":
            return False
        variant_toks = self._tokens(variant)
        if len(variant_toks) != 2:
            return False

        for idx in range(len(query_tokens) - len(variant_toks) + 1):
            if query_tokens[idx:idx + len(variant_toks)] != variant_toks:
                continue
            tail = query_tokens[idx + len(variant_toks):idx + len(variant_toks) + 8]
            if len(tail) < 2:
                continue
            if tail[0] not in self.BIOGRAPHICAL_ROLE_TOKENS:
                continue
            if any(tok in self.BIOGRAPHICAL_VERB_TOKENS for tok in tail[1:]):
                return True
            if "of" in tail[:4] and any(tok in self.INSTITUTION_FOLLOWERS for tok in tail):
                return True
        return False

    def _is_titled_biographical_full_name_context(self, query_tokens: List[str], variant: str) -> bool:
        if self.variant_type.get(variant) != "full":
            return False

        q = " ".join(query_tokens)
        if not q:
            return False

        title_regex = re.compile(r"(?i)\b(dr\.?|prof\.?|professor)\b")
        for match in title_regex.finditer(q):
            tail = q[match.end(): match.end() + 80]
            raw_tokens = [tok for tok in self.RAW_NAME_TOKEN_PATTERN.findall(tail) if tok]
            if len(raw_tokens) < 2:
                continue

            name_tokens: List[str] = []
            for raw_tok in raw_tokens[:4]:
                norm_toks = self._tokens(raw_tok)
                if not norm_toks:
                    break
                if any(tok in self.STOP_WORDS or tok in self.INSTITUTION_FOLLOWERS for tok in norm_toks):
                    break
                name_tokens.extend(norm_toks)
                if len(name_tokens) >= 4:
                    break
            if len(name_tokens) < 2:
                continue

            surname = name_tokens[-1]
            given = name_tokens[:-1]
            candidates = {
                " ".join(given + [surname]),
                " ".join([surname] + given),
            }
            initials = [tok[0] for tok in given if tok]
            if initials:
                candidates.add(f"{initials[0]} {surname}")
                candidates.add(f"{surname} {initials[0]}")
                if len(initials) > 1:
                    initial_form = " ".join(initials)
                    candidates.add(f"{initial_form} {surname}")
                    candidates.add(f"{surname} {initial_form}")
            if variant not in candidates:
                continue

            title_token = self._tokens(match.group(0))
            if not title_token:
                continue
            span_tokens = title_token + name_tokens
            for idx in range(len(query_tokens) - len(span_tokens) + 1):
                if query_tokens[idx:idx + len(span_tokens)] != span_tokens:
                    continue
                tail_tokens = query_tokens[idx + len(span_tokens):idx + len(span_tokens) + 10]
                if not tail_tokens:
                    continue
                if tail_tokens[0] in self.BIOGRAPHICAL_VERB_TOKENS:
                    return True
                if any(tok in {"authority", "authorities", "expert", "experts", "field", "meeting"} for tok in tail_tokens[:6]):
                    return True

        return False

    def _matched_surname_idx(self, query_tokens: List[str], variant: str) -> int | None:
        if self.variant_type.get(variant, "surname") == "surname":
            toks = self._tokens(variant)
            if len(toks) != 1:
                return None
            target = toks[0]
            for idx, tok in enumerate(query_tokens):
                if tok == target:
                    return idx
            return None
        return self._full_variant_surname_idx(query_tokens, variant)

    def _full_variant_match_spans(self, query_tokens: List[str], variant: str) -> List[Tuple[int, int]]:
        variant_toks = self._tokens(variant)
        if not variant_toks:
            return []
        spans: List[Tuple[int, int]] = []
        m = len(variant_toks)
        for idx in range(len(query_tokens) - m + 1):
            if query_tokens[idx:idx + m] == variant_toks:
                spans.append((idx, idx + m))
        return spans

    def _full_variant_recovered_match_spans(self, query_tokens: List[str], variant: str) -> List[Tuple[int, int]]:
        exact_spans = self._full_variant_match_spans(query_tokens, variant)
        if exact_spans:
            return exact_spans

        variant_toks = self._tokens(variant)
        if len(variant_toks) != 3 or len(variant_toks[0]) < 4:
            return []

        spans: List[Tuple[int, int]] = []
        for idx in range(len(query_tokens) - 2):
            span = query_tokens[idx:idx + 3]
            if span[1:] != variant_toks[1:]:
                continue
            if span[0] == variant_toks[0]:
                continue
            if SequenceMatcher(None, span[0], variant_toks[0]).ratio() >= 0.8:
                spans.append((idx, idx + 3))
        if spans:
            return spans

        for idx in range(len(query_tokens) - 1):
            compact = f"{query_tokens[idx]} {query_tokens[idx + 1]}"
            if variant in self.compact_full_variants_by_form.get(compact, set()):
                spans.append((idx, idx + 2))
        return spans

    def _is_overlapping_full_submatch(
        self,
        query_tokens: List[str],
        variant: str,
        found_raw: Set[str],
    ) -> bool:
        if self.variant_type.get(variant) != "full":
            return False
        variant_toks = self._tokens(variant)
        if len(variant_toks) < 2:
            return False

        own_spans = self._full_variant_match_spans(query_tokens, variant)
        if not own_spans:
            return False

        for other in found_raw:
            if other == variant or self.variant_type.get(other) != "full":
                continue
            other_toks = self._tokens(other)
            if len(other_toks) <= len(variant_toks):
                continue
            for start, end in own_spans:
                for other_start, other_end in self._full_variant_recovered_match_spans(query_tokens, other):
                    if other_start <= start and end <= other_end:
                        return True
        return False

    def _expand_compact_full_equivalents(self, variants: Set[str]) -> Set[str]:
        expanded = set(variants)
        for variant in list(variants):
            expanded.update(self.compact_full_variant_equivalents.get(variant, set()))
        return expanded

    def _candidate_focus_signal_score(
        self,
        query: str,
        query_tokens: List[str],
        paper_id: str,
        matched_variants: Set[str],
    ) -> tuple[int, int]:
        best_score = 0
        best_pos = -1

        for variant in matched_variants:
            if paper_id not in self.variant_to_papers.get(variant, set()):
                continue
            if self.variant_type.get(variant, "surname") != "surname":
                continue

            signal_type, _, surname_idx = self._get_surname_signal_details(query, variant)
            if signal_type == "none" or surname_idx is None:
                continue
            if signal_type == "possessive" and self._passes_possessive_context(query_tokens, surname_idx):
                score = 3
            elif signal_type == "author_verb" and self._passes_author_verb_context(query_tokens, surname_idx):
                score = 2
            elif signal_type == "et_al":
                score = 1
            else:
                continue

            if score > best_score or (score == best_score and surname_idx > best_pos):
                best_score = score
                best_pos = surname_idx

        return best_score, best_pos

    def _query_implies_nonsole_authorship(self, query_tokens: List[str]) -> bool:
        patterns = (
            ["one", "of", "its", "authors"],
            ["one", "of", "the", "authors"],
            ["one", "of", "his", "authors"],
            ["one", "of", "her", "authors"],
        )
        for pattern in patterns:
            width = len(pattern)
            for idx in range(len(query_tokens) - width + 1):
                if query_tokens[idx:idx + width] == pattern:
                    return True
        return False

    def _candidate_author_count(self, paper_id: str) -> int:
        paper = self.paper_lookup.get(paper_id, {})
        authors_field = html.unescape(str(paper.get("authors", "") or ""))
        if not authors_field.strip():
            return 0
        return len([a.strip() for a in self.AUTHOR_SEP_PATTERN.split(authors_field) if a.strip()])

    def _prefer_nonsole_author_candidates(
        self,
        query_tokens: List[str],
        ranked: List[str],
        matched_variants: Set[str],
    ) -> List[str]:
        if len(ranked) < 2:
            return ranked
        if not self._query_implies_nonsole_authorship(query_tokens):
            return ranked

        person_keys = {self._variant_person_key(v) for v in matched_variants}
        person_keys.discard(None)
        if len(person_keys) != 1:
            return ranked
        if not any(self.variant_type.get(variant) == "full" for variant in matched_variants):
            return ranked

        candidate_scores = {
            pid: self._candidate_author_count(pid)
            for pid in ranked
        }
        if len(set(candidate_scores.values())) == 1:
            return ranked

        rescored = [
            (pid, candidate_scores[pid], -ranked.index(pid))
            for pid in ranked
        ]
        rescored.sort(key=lambda item: item[2], reverse=True)
        rescored.sort(key=lambda item: item[1], reverse=True)
        return [pid for pid, _, _ in rescored]

    def _prefer_focal_possessive_mentions(
        self,
        query: str,
        query_tokens: List[str],
        ranked: List[str],
        matched_variants: Set[str],
    ) -> List[str]:
        if len(ranked) < 2:
            return ranked

        candidate_scores = {
            pid: self._candidate_focus_signal_score(query, query_tokens, pid, matched_variants)
            for pid in ranked
        }
        if not any(score == 3 for score, _ in candidate_scores.values()):
            return ranked
        if not any(score == 1 for score, _ in candidate_scores.values()):
            return ranked

        rescored = [
            (pid, candidate_scores[pid][0], candidate_scores[pid][1], -ranked.index(pid))
            for pid in ranked
        ]
        rescored.sort(key=lambda item: item[3], reverse=True)
        rescored.sort(key=lambda item: item[2], reverse=True)
        rescored.sort(key=lambda item: item[1], reverse=True)
        return [pid for pid, _, _, _ in rescored]

    def _matched_person_key_count(self, matched_variants: Set[str]) -> int:
        person_keys = {self._variant_person_key(v) for v in matched_variants}
        person_keys.discard(None)
        return len(person_keys)

    def _collect_near_miss_full_variants(self, query_tokens: List[str]) -> Set[str]:
        recovered: Set[str] = set()
        if not self.near_miss_full_variants_by_suffix:
            return recovered

        token_count = len(query_tokens)
        for idx in range(token_count - 2):
            span = query_tokens[idx:idx + 3]
            suffix = (span[1], span[2])
            candidates = self.near_miss_full_variants_by_suffix.get(suffix, [])
            if not candidates:
                continue
            for first_tok, variant in candidates:
                if span[0] == first_tok:
                    continue
                if SequenceMatcher(None, span[0], first_tok).ratio() >= 0.8:
                    recovered.add(variant)
        return recovered

    def _collect_compact_full_variants(self, query_tokens: List[str]) -> Set[str]:
        recovered: Set[str] = set()
        if not self.compact_full_variants_by_form:
            return recovered

        for idx in range(len(query_tokens) - 1):
            compact = f"{query_tokens[idx]} {query_tokens[idx + 1]}"
            recovered.update(self.compact_full_variants_by_form.get(compact, set()))
        return recovered

    def _passes_weak_cue_initial_surname_distance(
        self,
        query_tokens: List[str],
        variant: str,
        cue_phrase: str | None,
    ) -> bool:
        if cue_phrase not in self.WEAK_CUE_PHRASES:
            return True

        variant_toks = self._tokens(variant)
        if len(variant_toks) != 2 or len(variant_toks[0]) != 1:
            return True

        cue_toks = self._tokens(cue_phrase)
        if not cue_toks:
            return True

        surname = variant_toks[1]
        cue_len = len(cue_toks)
        for idx in range(len(query_tokens) - cue_len + 1):
            if query_tokens[idx:idx + cue_len] != cue_toks:
                continue
            window = query_tokens[idx + cue_len:idx + cue_len + self.AUTHOR_LIST_WINDOW]
            if surname not in window:
                continue
            surname_pos = idx + cue_len + window.index(surname)
            if surname_pos - (idx + cue_len) <= self.WEAK_CUE_INITIAL_SURNAME_MAX_GAP:
                return True
        return False

    def _get_surname_signal_details(self, query: str, surname: str) -> Tuple[str, str | None, int | None]:
        signal_type, cue_phrase, surname_idx = super()._get_surname_signal_details(query, surname)
        if signal_type != "none":
            return signal_type, cue_phrase, surname_idx

        q_tokens = self._tokens(query)
        for idx in range(len(q_tokens) - 1):
            if q_tokens[idx] == surname and q_tokens[idx + 1] == "s":
                return "possessive", None, idx
        return signal_type, cue_phrase, surname_idx

    def _is_address_like_full_variant(self, variant: str) -> bool:
        toks = self._tokens(variant)
        return len(toks) == 2 and toks[1] in self.STATE_REGION_CODES and len(toks[0]) >= self.MIN_SURNAME_LEN

    def _has_affiliation_address_context(self, text: str, variant: str) -> bool:
        variant_toks = self._tokens(variant)
        if len(variant_toks) != 2:
            return False

        text_toks = self._tokens(text)
        if not text_toks:
            return False

        for idx in range(len(text_toks) - 1):
            if text_toks[idx:idx + 2] != variant_toks:
                continue
            window_start = max(0, idx - 6)
            window_end = min(len(text_toks), idx + 6)
            window = text_toks[window_start:window_end]
            if any(tok in self.AFFILIATION_ENTITY_TOKENS for tok in window):
                return True
        return False

    def _looks_like_person_name_tokens(self, toks: List[str]) -> bool:
        if not (1 <= len(toks) <= 4):
            return False
        substantive = 0
        for tok in toks:
            if tok in self.ADDRESS_CONNECTOR_TOKENS:
                continue
            if len(tok) == 1:
                substantive += 1
                continue
            if len(tok) >= 2 and tok.isalpha():
                substantive += 1
                continue
            return False
        return substantive >= 1

    def _looks_like_structured_affiliation_tail(self, tail: str, tail_toks: List[str]) -> bool:
        tail = str(tail or "")
        if len(tail_toks) < 2:
            return False

        if any(tok in self.AFFILIATION_START_TOKENS for tok in tail_toks[:4]):
            return True
        if any(tok in self.AFFILIATION_ENTITY_TOKENS for tok in tail_toks[:8]):
            return True

        comma_count = tail.count(",")
        has_digit = any(ch.isdigit() for ch in tail)
        has_amp = "&" in tail
        first_chunk = tail.split(",", 1)[0].strip()
        first_chunk_toks = self._tokens(first_chunk)

        if comma_count >= 2 and (has_digit or has_amp):
            if len(first_chunk_toks) == 1:
                return True
            return not self._looks_like_person_name_tokens(first_chunk_toks)

        return False

    def _looks_like_editorial_role_tail(self, tail: str, tail_toks: List[str]) -> bool:
        tail_norm = self._normalize_text(tail)
        matched_prefix = None
        for prefix in self.EDITORIAL_ROLE_PREFIXES:
            if tail_norm.startswith(prefix):
                matched_prefix = prefix
                break
        if matched_prefix is None:
            return False

        role_toks = matched_prefix.split()
        remainder_toks = tail_toks[len(role_toks):]
        if not remainder_toks:
            return False

        if remainder_toks[0] in self.journal_names:
            return True
        if any(tok in self.PUBLICATION_FULL_NAME_TOKENS for tok in remainder_toks[:4]):
            return True
        if any(tok in self.AFFILIATION_START_TOKENS for tok in remainder_toks[:6]):
            return True
        if any(tok in self.AFFILIATION_ENTITY_TOKENS for tok in remainder_toks[:8]):
            return True
        if any(ch in str(tail or "") for ch in {"&", ","}):
            return True
        return False

    def _looks_like_acronym_led_affiliation_tail(self, tail: str, tail_toks: List[str]) -> bool:
        raw_match = re.match(r"\s*([A-Z]{2,})(?:\s+|[-(])", str(tail or ""))
        if raw_match is None:
            return False

        first_window = tail_toks[:12]
        institution_markers = {
            "center", "centre", "college", "department", "departments", "faculte", "faculty",
            "hospital", "hospitalier", "institut", "institute", "laboratory", "lab",
            "medical", "medicine", "research", "school", "service", "universitaire",
            "university", "universite",
        }
        if any(tok in institution_markers for tok in first_window):
            return True

        if any(ch.isdigit() for ch in str(tail or "")) and any(tok in {"france", "marseille"} for tok in first_window):
            return True
        if "&" in str(tail or ""):
            return True
        return False

    def _looks_like_addressed_affiliation_tail(self, tail: str) -> bool:
        chunks = [chunk.strip() for chunk in str(tail or "").split(",") if chunk.strip()]
        if len(chunks) < 3:
            return False

        first_chunk_toks = self._tokens(chunks[0])
        if not first_chunk_toks:
            return False

        has_region_chunk = any(
            len(self._tokens(chunk)) == 1 and self._tokens(chunk)[0] in self.STATE_REGION_CODES
            for chunk in chunks[1:4]
        )
        has_postal_chunk = any(any(ch.isdigit() for ch in chunk) for chunk in chunks[1:])
        if not (has_region_chunk or has_postal_chunk):
            return False

        addressed_affiliation_markers = self.AFFILIATION_ENTITY_TOKENS.union({"health", "research", "development"})
        return any(tok in addressed_affiliation_markers for tok in first_chunk_toks)

    def _looks_like_affiliation_tailed_direct_name(self, author: str) -> bool:
        author = str(author or "").strip()
        if "," not in author:
            return False

        lead, tail = author.split(",", 1)
        lead_toks = self._tokens(lead)
        tail_toks = self._tokens(tail)
        if not (2 <= len(lead_toks) <= 4) or len(tail_toks) < 2:
            return False

        if any(tok in self.INSTITUTION_FOLLOWERS for tok in lead_toks):
            return False

        tail_norm = self._normalize_text(tail)
        if any(tail_norm.startswith(prefix) for prefix in self.AFFILIATION_LEAD_PREFIXES):
            return True

        if self._looks_like_editorial_role_tail(tail, tail_toks):
            return True

        if self._looks_like_acronym_led_affiliation_tail(tail, tail_toks):
            return True

        if self._looks_like_structured_affiliation_tail(tail, tail_toks):
            return True

        if self._looks_like_addressed_affiliation_tail(tail):
            return True

        if any(tok in self.AFFILIATION_ENTITY_TOKENS for tok in tail_toks[:6]):
            return True

        return any(tok in self.AFFILIATION_START_TOKENS for tok in tail_toks[:4])

    def _passes_author_verb_context(self, query_tokens: List[str], surname_idx: int | None) -> bool:
        if not super()._passes_author_verb_context(query_tokens, surname_idx):
            return False
        if surname_idx is None or surname_idx + 1 >= len(query_tokens):
            return False

        prev_token = query_tokens[surname_idx - 1] if surname_idx - 1 >= 0 else None
        verb_token = query_tokens[surname_idx + 1]
        next_token = query_tokens[surname_idx + 2] if surname_idx + 2 < len(query_tokens) else None
        if verb_token == "points" and next_token not in {"out", "to"}:
            return False
        if (
            prev_token in self.AUTHOR_LIST_JOINERS
            and not self._has_adjacent_full_name_context(query_tokens, surname_idx)
            and not self._has_preceding_author_like_coordination(query_tokens, surname_idx)
        ):
            return False
        if (
            prev_token
            and len(prev_token) > 1
            and prev_token.isalpha()
            and prev_token not in self.STOP_WORDS
            and prev_token not in self.AUTHOR_LIST_JOINERS
            and prev_token not in self.GREETING_TOKENS
            and not self._has_adjacent_full_name_context(query_tokens, surname_idx)
        ):
            return False
        if (
            prev_token in self.CLAUSAL_SUBJECT_TOKENS
            and not self._has_adjacent_full_name_context(query_tokens, surname_idx)
        ):
            return False
        return True

    def _is_affiliation_led_segment(self, author: str) -> bool:
        author = str(author or "").strip()
        if not author:
            return True
        normalized = self._normalize_text(author)
        if not normalized:
            return True

        if any(normalized.startswith(prefix) for prefix in self.AFFILIATION_LEAD_PREFIXES):
            return True

        toks = normalized.split()
        if len(toks) >= 2 and toks[0] in self.AFFILIATION_START_TOKENS and toks[1] in {"for", "of"}:
            return True
        if toks and toks[0] in {"from", "the"} and any(tok in self.AFFILIATION_START_TOKENS for tok in toks[:4]):
            return True
        return False

    def _parse_author_name_variants(self, author: str):
        author = str(author or "").strip()
        if not author:
            return []

        if author.endswith(","):
            author = author[:-1].strip()

        if self._looks_like_affiliation_tailed_direct_name(author):
            author = author.split(",", 1)[0].strip()

        surname_suffix_match = re.search(r"(?i)\b([A-Za-z][A-Za-z'`.-]{3,})[\-\u2010\u2011\u2012\u2013\u2014]([A-Za-z])\s*$", author)
        if surname_suffix_match:
            toks = self._tokens(author)
            if len(toks) >= 3 and toks[-2] == self._normalize_text(surname_suffix_match.group(1)) and toks[-1] == self._normalize_text(surname_suffix_match.group(2)):
                return [(toks[:-2], [toks[-2], toks[-1]], True)]

        if "," in author:
            last_raw, first_raw = author.split(",", 1)
            last_toks = self._tokens(last_raw)
            return [
                (first_toks, last_toks, "-" in last_raw)
                for first_toks in self._expand_first_name_variants(first_raw)
                if last_toks
            ]

        direct_alias_match = re.match(r"^(?P<first>.+?)\s+(?P<last>[^\s()]+)\s*$", author)
        if direct_alias_match and "(" in author and ")" in author:
            last_toks = self._tokens(direct_alias_match.group("last"))
            return [
                (first_toks, last_toks, "-" in direct_alias_match.group("last"))
                for first_toks in self._expand_first_name_variants(direct_alias_match.group("first"))
                if last_toks
            ]

        toks = self._tokens(author)
        if len(toks) >= 2:
            last_raw_match = re.search(r"([A-Za-z][A-Za-z'`.-]*)\s*$", author)
            last_raw = last_raw_match.group(1) if last_raw_match else toks[-1]
            variants = [(toks[:-1], [toks[-1]], "-" in last_raw)]
            if len(toks) == 2:
                variants.append(([toks[0]], [toks[1]], "-" in last_raw))
            elif len(toks) == 3:
                # Only synthesize short edge-token aliases for direct 3-token names when
                # at least one token is actually initial-like. This avoids false variants
                # such as "won t" from ordinary names like "Won Tae Yoon".
                if any(len(tok) == 1 for tok in toks):
                    variants.append(([toks[0]], [toks[1]], False))
                    variants.append(([toks[1]], [toks[0]], False))
                    variants.append(([toks[0]], [toks[2]], "-" in last_raw))
            elif len(toks) == 4:
                # Some four-token author names appear with an alternate surname-final
                # rendering in queries (e.g. "Joe Poh Sheng Yeong" vs metadata
                # "Joe Yeong Poh Sheng"). Add a conservative alternate parse that
                # treats the second token as the surname and keeps the remaining
                # tokens in-order as the given-name sequence.
                if (
                    all(len(tok) >= 2 for tok in toks)
                    and toks[1] not in self.STOP_WORDS
                    and toks[1] not in self.INSTITUTION_FULL_NAME_TOKENS
                ):
                    variants.append(([toks[0], toks[2], toks[3]], [toks[1]], False))

            deduped_variants = []
            seen_variant_keys = set()
            for first_toks, last_toks, surname_hyphenated in variants:
                key = (tuple(first_toks), tuple(last_toks), surname_hyphenated)
                if key in seen_variant_keys:
                    continue
                seen_variant_keys.add(key)
                deduped_variants.append((first_toks, last_toks, surname_hyphenated))
            return deduped_variants

        if len(toks) == 1:
            return [([], toks, False)]
        return []

    def _create_name_variants(
        self,
        first_toks: List[str],
        last_toks: List[str],
        surname_hyphenated: bool = False,
    ) -> Set[Tuple[str, str]]:
        variants = super()._create_name_variants(first_toks, last_toks, surname_hyphenated=surname_hyphenated)
        if (
            surname_hyphenated
            and len(last_toks) == 2
            and len(last_toks[1]) == 1
            and len(last_toks[0]) >= self.MIN_SURNAME_LEN
            and not self._is_soft_blocked(last_toks[0])
            and not self._is_common_english_token([last_toks[0]])
        ):
            variants.add((last_toks[0], "surname"))
        return {
            (variant, vtype)
            for variant, vtype in variants
            if not (
                vtype == "full"
                and (
                    self._is_address_like_full_variant(variant)
                    or self._is_institution_like_full_variant(variant)
                    or self._is_publication_like_full_variant(variant)
                )
            )
        }

    def set_collection(self, collection: Any):
        self.root = _TrieNode()
        self.variant_to_papers = {}
        self.variant_type = {}
        self.paper_lookup = {}
        self.journal_names = set()
        self.full_name_variant_blacklist = set()
        self.near_miss_full_variants_by_suffix = {}
        self.compact_full_variants_by_form = {}
        self.compact_full_variant_equivalents = {}
        self.query_debug = {}
        parsed: List[Tuple[str, List[str], List[str], bool]] = []
        text_bigram_doc_freq: Counter[str] = Counter()

        for paper in collection:
            pid = str(paper.get("cord_uid", "")).strip()
            if pid and pid not in self.paper_lookup:
                self.paper_lookup[pid] = paper

            journal = self._normalize_text(str(paper.get("journal", "") or ""))
            if journal:
                self.journal_names.add(journal)

            title = str(paper.get("title", "") or "")
            abstract = str(paper.get("abstract", "") or "")
            text_tokens = self._tokens(f"{title} {journal} {abstract}")
            paper_bigrams = {
                f"{text_tokens[idx]} {text_tokens[idx + 1]}"
                for idx in range(len(text_tokens) - 1)
            }
            text_bigram_doc_freq.update(paper_bigrams)

            # EN metadata often carries HTML entities like "&amp;" in affiliations.
            # Unescape first so the semicolon inside the entity does not split fake authors.
            authors_field = html.unescape(str(paper.get("authors", "") or ""))
            if not pid or not authors_field:
                continue

            raw_authors = [a.strip() for a in self.AUTHOR_SEP_PATTERN.split(authors_field) if a.strip()]
            for raw_author in raw_authors:
                if self._is_affiliation_led_segment(raw_author):
                    continue
                for first_toks, last_toks, surname_hyphenated in self._parse_author_name_variants(raw_author):
                    if last_toks:
                        parsed.append((pid, first_toks, last_toks, surname_hyphenated))

        generated_variants: List[Tuple[str, Set[Tuple[str, str]]]] = []
        two_token_full_variants: Set[str] = set()
        for pid, first_toks, last_toks, surname_hyphenated in parsed:
            variants = self._create_name_variants(first_toks, last_toks, surname_hyphenated=surname_hyphenated)
            generated_variants.append((pid, variants))
            for variant, vtype in variants:
                if vtype == "full" and len(variant.split()) == 2:
                    two_token_full_variants.add(variant)

        self.full_name_variant_blacklist = {
            variant for variant in two_token_full_variants
            if text_bigram_doc_freq.get(variant, 0) >= self.FULL_NAME_CORPUS_PHRASE_MIN_DOC_FREQ
        }

        for pid, variants in generated_variants:
            for variant, vtype in variants:
                if (
                    vtype == "full"
                    and self._is_address_like_full_variant(variant)
                    and self._has_affiliation_address_context(str(self.paper_lookup.get(pid, {}).get("authors", "") or ""), variant)
                ):
                    continue
                if vtype == "full" and variant in self.full_name_variant_blacklist:
                    continue
                if variant not in self.variant_to_papers:
                    self.variant_to_papers[variant] = {pid}
                    self.variant_type[variant] = vtype
                    self._insert_variant(variant)
                else:
                    self.variant_to_papers[variant].add(pid)

        suffix_index: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
        compact_index: Dict[str, Set[str]] = {}
        compact_equivalents: Dict[str, Set[str]] = {}
        for variant, vtype in self.variant_type.items():
            if vtype != "full":
                continue
            variant_toks = variant.split()
            if len(variant_toks) == 3:
                for merge_idx in (0, 1):
                    if len(variant_toks[merge_idx]) < 2 or len(variant_toks[merge_idx + 1]) < 2:
                        continue
                    compact_toks = list(variant_toks)
                    compact_toks[merge_idx:merge_idx + 2] = [variant_toks[merge_idx] + variant_toks[merge_idx + 1]]
                    compact_form = " ".join(compact_toks)
                    compact_index.setdefault(compact_form, set()).add(variant)
                    compact_equivalents.setdefault(compact_form, set()).add(variant)
                    compact_equivalents.setdefault(variant, set()).add(compact_form)
            if len(variant_toks) != 3 or len(variant_toks[0]) < 4:
                continue
            suffix = (variant_toks[1], variant_toks[2])
            suffix_index.setdefault(suffix, []).append((variant_toks[0], variant))
        self.near_miss_full_variants_by_suffix = suffix_index
        self.compact_full_variants_by_form = compact_index
        self.compact_full_variant_equivalents = compact_equivalents

        self.candidate_reranker.set_collection(collection)
    def process(self, query: str, collection: Any, dataset: str = "test") -> List[str] | None:
        q_tokens = self._tokens(query)
        if not q_tokens or not self.variant_to_papers:
            return None
        active_query_id = str(getattr(self, "_active_query_id", "") or "")

        found_raw = self._find_variants_in_query(q_tokens)
        found_raw.update(self._collect_near_miss_full_variants(q_tokens))
        found_raw.update(self._collect_compact_full_variants(q_tokens))
        titled_name_variants = self._extract_titled_name_variants(query)
        found_raw.update(titled_name_variants)
        cue_extracted_variants = self._extract_cue_phrase_variants(query)
        citation_extracted_variants = self._extract_citation_style_variants(query)
        found_raw.update(cue_extracted_variants)
        found_raw.update(citation_extracted_variants)
        if not found_raw:
            return None

        found: Set[str] = set()
        coordinated_surname_variants: Set[str] = set()
        rejected: List[Tuple[str, str]] = []
        titled_supported_surnames = {
            self._tokens(variant)[-1]
            for variant in titled_name_variants
            if self.variant_type.get(variant) == "full" and self._tokens(variant)
        }
        cue_variant_cues = {
            variant: self._cue_phrases_for_extracted_variant(query, variant)
            for variant in cue_extracted_variants
        }
        for variant in found_raw:
            papers = self.variant_to_papers.get(variant, set())
            if not papers:
                rejected.append((variant, "no_papers"))
                continue
            if self._is_hard_blocked(variant):
                continue

            if variant in cue_extracted_variants:
                cue_phrases = cue_variant_cues.get(variant, set())
                title_surname = variant.split()[-1] if variant else ""
                if self._is_titled_possessive_fragment_full_match(q_tokens, variant):
                    rejected.append((variant, "titled_possessive_fragment"))
                    continue
                if len(self._tokens(variant)) == 1 and any(cue in self.WEAK_CUE_PHRASES for cue in cue_phrases):
                    rejected.append((variant, "weak_single_token_cue"))
                    continue
                if len(self._tokens(variant)) == 1:
                    title_cues = [cue for cue in cue_phrases if cue in {"dr ", "prof", "professor"}]
                    if (
                        variant not in titled_supported_surnames
                        and any(self._is_secondary_token_after_title_cue(query, variant, cue) for cue in title_cues)
                    ):
                        rejected.append((variant, "secondary_token_after_title_cue"))
                        continue
                if self._has_definite_article_before_single_token_variant(q_tokens, variant):
                    rejected.append((variant, "definite_article_prefix"))
                    continue
                if self._is_source_attribution_title_context(query, "dr ", title_surname):
                    rejected.append((variant, "source_attribution_context"))
                    continue
                surname_idx = None
                q_variant_tokens = self._tokens(query)
                surname_token = title_surname
                for idx, tok in enumerate(q_variant_tokens):
                    if tok == surname_token:
                        surname_idx = idx
                        break
                if self._is_coauthor_context(q_variant_tokens, surname_idx):
                    rejected.append((variant, "coauthor_context"))
                    continue
                if self._is_organization_context(q_variant_tokens, surname_idx):
                    rejected.append((variant, "organization_context"))
                    continue
                found.add(variant)
                continue

            if variant in citation_extracted_variants:
                found.add(variant)
                continue

            if self.variant_type.get(variant, "surname") == "surname":
                if self._has_definite_article_before_single_token_variant(q_tokens, variant):
                    rejected.append((variant, "definite_article_prefix"))
                    continue
                if self._is_raw_query_acronym_match(query, variant):
                    rejected.append((variant, "uppercase_acronym"))
                    continue
                signal_type, cue_phrase, surname_idx = self._get_surname_signal_details(query, variant)
                if signal_type == "none":
                    continue
                if signal_type in {"cue_phrase", "author_list"} and cue_phrase in self.WEAK_CUE_PHRASES:
                    rejected.append((variant, "weak_single_token_cue"))
                    continue
                if signal_type == "cue_phrase" and self._is_adjacent_handle_title_surname_context(
                    query, variant, cue_phrase
                ):
                    rejected.append((variant, "adjacent_handle_title_surname_context"))
                    continue
                if signal_type == "cue_phrase" and self._is_handle_prefixed_title_context(query, variant, cue_phrase):
                    rejected.append((variant, "handle_prefixed_title_context"))
                    continue
                if signal_type == "cue_phrase" and self._is_titled_longer_name_with_lab_context(
                    q_tokens, surname_idx, cue_phrase
                ):
                    rejected.append((variant, "titled_longer_name_with_lab_context"))
                    continue
                if (
                    signal_type == "cue_phrase"
                    and cue_phrase in {"author", "authors"}
                    and self._has_following_name_token_after_surname(q_tokens, surname_idx)
                ):
                    rejected.append((variant, "incomplete_name_after_author_cue"))
                    continue
                if self._is_coauthor_context(q_tokens, surname_idx):
                    rejected.append((variant, "coauthor_context"))
                    continue
                if self._is_bracketed_bare_name_match(query, variant) and (
                    signal_type not in {"et_al"}
                    and cue_phrase not in {"author", "authors", "prof", "professor", "dr "}
                ):
                    rejected.append((variant, "bracketed_bare_name_context"))
                    continue
                if self._is_organization_context(q_tokens, surname_idx):
                    rejected.append((variant, "organization_context"))
                    continue
                if signal_type in {"cue_phrase", "author_list"} and not self._passes_cue_phrase_context(
                    query, q_tokens, variant, cue_phrase, surname_idx
                ):
                    rejected.append((variant, "cue_phrase_context"))
                    continue
                if signal_type in {"cue_phrase", "author_list"} and self._has_coordinated_author_list(q_tokens, surname_idx):
                    coordinated_surname_variants.add(variant)
                if signal_type == "possessive" and not self._passes_possessive_context(q_tokens, surname_idx):
                    rejected.append((variant, "possessive_context"))
                    continue
                if signal_type == "et_al" and self._is_comparative_reference_context(query, variant):
                    rejected.append((variant, "comparative_reference_context"))
                    continue
                if signal_type == "author_verb" and not self._passes_author_verb_context(q_tokens, surname_idx):
                    rejected.append((variant, "author_verb_context"))
                    continue
                if signal_type == "author_verb" and self._is_handle_terminal_surname_author_verb_context(query, variant):
                    rejected.append((variant, "handle_terminal_surname_author_verb_context"))
                    continue
                if signal_type == "author_verb" and self._is_commentary_attribution_context(q_tokens, surname_idx):
                    rejected.append((variant, "commentary_attribution_context"))
                    continue
                if signal_type not in {"cue_phrase", "et_al"} and self._is_soft_blocked(variant):
                    rejected.append((variant, "soft_blocked"))
                    continue
            elif self._is_contraction_fragment_full_match(query, variant):
                rejected.append((variant, "contraction_fragment"))
                continue
            elif self._is_possessive_fragment_full_match(query, variant):
                rejected.append((variant, "possessive_fragment"))
                continue
            elif self._is_titled_possessive_fragment_full_match(q_tokens, variant):
                rejected.append((variant, "titled_possessive_fragment"))
                continue
            elif self._is_elided_clitic_fragment_full_match(query, variant):
                rejected.append((variant, "elided_clitic_fragment"))
                continue
            elif self._is_incomplete_titled_name_fragment(query, variant):
                rejected.append((variant, "incomplete_titled_name_fragment"))
                continue
            elif self._is_incomplete_leading_full_name_fragment(q_tokens, variant):
                rejected.append((variant, "incomplete_leading_full_name_fragment"))
                continue
            elif self._is_overlapping_full_submatch(q_tokens, variant, found_raw):
                rejected.append((variant, "overlapping_full_submatch"))
                continue
            elif self._is_truncated_full_name_fragment(q_tokens, variant):
                rejected.append((variant, "truncated_full_name_fragment"))
                continue

            if self.variant_type.get(variant) == "full":
                surname_idx = self._full_variant_surname_idx(q_tokens, variant)
                if self._is_social_handle_variant_match(query, variant):
                    rejected.append((variant, "social_handle_context"))
                    continue
                if self._is_single_token_social_handle_fragment(query, variant):
                    rejected.append((variant, "single_token_social_handle_fragment"))
                    continue
                if self._is_greeting_handle_fragment_match(query, variant):
                    rejected.append((variant, "greeting_handle_context"))
                    continue
                if self._is_biographical_appositive_context(q_tokens, variant):
                    rejected.append((variant, "biographical_appositive_context"))
                    continue
                if self._is_titled_biographical_full_name_context(q_tokens, variant):
                    rejected.append((variant, "titled_biographical_full_name_context"))
                    continue
                if self._is_source_metadata_context_for_full_variant(query, q_tokens, variant):
                    rejected.append((variant, "source_metadata_context"))
                    continue
                if self._is_institution_like_full_variant(variant):
                    rejected.append((variant, "institution_like_full_variant"))
                    continue
                if self._is_source_study_context_for_full_variant(q_tokens, variant):
                    rejected.append((variant, "source_study_context"))
                    continue
                if self._is_bracketed_bare_name_match(query, variant):
                    rejected.append((variant, "bracketed_bare_name_context"))
                    continue
                if self._is_organization_context(q_tokens, surname_idx):
                    rejected.append((variant, "organization_context"))
                    continue
                if self._is_commentary_attribution_context(q_tokens, surname_idx):
                    rejected.append((variant, "commentary_attribution_context"))
                    continue

            if (
                self.variant_type.get(variant) == "full"
                and not self._passes_initial_surname_context(query, q_tokens, variant)
            ):
                rejected.append((variant, "initial_surname_context"))
                continue
            if (
                self.variant_type.get(variant) == "full"
                and not self._passes_weak_cue_initial_surname_distance(
                    q_tokens,
                    variant,
                    self._get_surname_signal_details(query, variant.split()[-1])[1],
                )
            ):
                rejected.append((variant, "weak_cue_initial_surname_distance"))
                continue

            found.add(variant)

        if not found:
            return None

        full_variants = [variant for variant in found if self.variant_type.get(variant) == "full"]
        if full_variants:
            original_full_variants = set(full_variants)
            found_for_matching = self._expand_full_variants_with_initial_backoff(query, q_tokens, original_full_variants)
            found_for_matching = self._expand_compact_full_equivalents(found_for_matching)
            found_for_matching.update(v for v in coordinated_surname_variants if v in found)
        else:
            original_full_variants = set()
            found_for_matching = set(found)

        matching_papers: Set[str] | None = None
        used_union_fallback = False
        ordered = sorted(found_for_matching, key=lambda variant: (self.variant_type.get(variant) != "full", -len(variant)))
        for variant in ordered:
            papers = self.variant_to_papers.get(variant, set())
            if matching_papers is None:
                matching_papers = set(papers)
            else:
                reduced = matching_papers.intersection(papers)
                if not reduced:
                    used_union_fallback = len(found_for_matching) > 1
                    break
                matching_papers = reduced

        if not used_union_fallback and found_for_matching != original_full_variants:
            used_union_fallback = True

        if used_union_fallback:
            matching_papers = set()
            for variant in found_for_matching:
                matching_papers.update(self.variant_to_papers.get(variant, set()))

        if not matching_papers:
            return None

        candidate_ids = sorted(matching_papers)
        if active_query_id:
            self.query_debug[active_query_id] = {
                "found_raw_variants": sorted(found_raw),
                "matched_variants": sorted(found),
                "matched_full_variants": sorted(full_variants),
                "matched_variants_for_matching": sorted(found_for_matching),
                "matched_variant_types": {
                    variant: self.variant_type.get(variant, "surname")
                    for variant in sorted(found)
                },
                "coordinated_surname_variants": sorted(coordinated_surname_variants),
                "rejected_variants": [
                    {"variant": variant, "reason": reason}
                    for variant, reason in sorted(rejected)
                ],
                "used_union_fallback": used_union_fallback,
                "candidate_ids": candidate_ids,
            }

        ranked = self._rank_candidates(q_tokens, matching_papers, found_for_matching)
        ranked = self._prefer_nonsole_author_candidates(q_tokens, ranked, found_for_matching)
        if not (self.candidate_reranker.enabled and self._matched_person_key_count(found_for_matching) > 1):
            ranked = self._prefer_focal_possessive_mentions(query, q_tokens, ranked, found_for_matching)
        reranked = self.candidate_reranker.rerank(query, ranked, collection, dataset=dataset)
        return self._reconcile_reranked_candidates(q_tokens, ranked, reranked, found_for_matching)
