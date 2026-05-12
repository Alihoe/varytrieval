import re
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
try:
    from wordfreq import top_n_list
except ImportError:  # pragma: no cover - optional dependency fallback
    top_n_list = None

from .base_component import BaseComponent
from src.utils.candidate_reranker import ComponentCandidateReranker


class _TrieNode:
    __slots__ = ("children", "variants")

    def __init__(self):
        self.children = {}
        self.variants = []


class AuthorDetector(BaseComponent):
    COMMON_ENGLISH_TOKEN_LIMIT = 10000
    TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
    NON_WORD_PATTERN = re.compile(r"[^\w\s]")
    MULTISPACE_PATTERN = re.compile(r"\s+")
    AUTHOR_SEP_PATTERN = re.compile(r"[;]")
    RAW_UPPER_TOKEN_PATTERN = r"\b{token}\b"
    PAREN_ALIAS_PATTERN = re.compile(r"^(?P<base>[^()]+?)\s*\((?P<alias>[^()]+)\)\s*$")
    MIN_TOKEN_LEN = 2
    MIN_SURNAME_LEN = 4
    SPECIAL_CHAR_TRANSLITERATIONS = str.maketrans(
        {
            "ø": "o",
            "Ø": "o",
            "ö": "o",
            "Ö": "o",
            "ä": "a",
            "Ä": "a",
            "ü": "u",
            "Ü": "u",
            "æ": "ae",
            "Æ": "ae",
            "œ": "oe",
            "Œ": "oe",
            "ß": "ss",
        }
    )

    STOP_WORDS = set(ENGLISH_STOP_WORDS)
    BLOCKED_SURNAMES = {
        # Covered by COMMON_ENGLISH_TOKENS at the current wordfreq threshold:
        # "that", "are", "not", "more", "new", "research", "science", "human", "medicine", "can", "just",
        # "still", "early", "over", "good", "high", "read", "see", "post", "risk", "severe", "blood",
        # "date", "field", "service", "best", "keep", "way", "daily", "link", "case", "model", "data",
        # "study", "paper", "trial", "group", "amp", "don", "you", "how", "even", "long", "said", "healthcare",
        # "birmingham", "western", "binding", "block", "fine", "dust", "fall", "harder", "cutting",
        "trump", "fauci", "lancet", "jama",
        # Common inhibitor / keyword collisions (e.g. "by cox, p2y12 ..." in platelet pathways).
        "cox",
    }
    NON_NAME_SINGLE_TOKENS = {
        "self", "it", "its", "this", "these", "those", "they", "them", "their",
        "someone", "somebody", "something", "anything", "nothing", "everything",
    }
    NON_NAME_ADJECTIVES = {
        "young", "old", "general", "effective", "different", "annual", "natural",
        "mechanical", "mechanically", "naturalized", "sick", "swift",
    }
    NON_NAME_COMMON_WORDS = {
        "chance", "light", "team", "cases", "million", "organ", "bind",
    }
    COLLECTIVE_AUTHOR_SUFFIXES = {
        "collaboration", "collaborators", "committee", "consortium", "group",
        "investigators", "network", "team",
    }
    TIME_UNIT_TOKENS = {
        "day", "days", "week", "weeks", "month", "months", "year", "years",
        "hour", "hours", "minute", "minutes", "second", "seconds",
    }
    NUMBER_WORD_TOKENS = {
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
        "eighteen", "nineteen", "twenty",
    }
    CUSTOM_STOP_WORDS = {
        "covid 19", "than the", "fauci", "socio", "lancet", "harms", "vivo", "jama", "coma",
        "parkinson", "achilles", "candida", "trump", "breeze", "prudence", "group study", "youngster",
        "biobank", "kawasaki", "forecasting", "padova", "harsh", "priori", "shields", "gram",
        "catching", "yawn", "stark", "gamble", "grimes", "sheilds", "sera", "fuss", "stalin", "milano",
        "ding ding",
        # Collective labels that show up in author lists but are not person names.
        "group recovery",
        "recovery group",
        "study members",
        "members study",
    }
    AFFILIATION_BLACKLIST = {
        "stanford",
    }
    GEO_ENTITY_BLACKLIST = {
        "africa", "england", "france", "guinea", "ireland", "israel",
        "malta", "monaco", "palau", "poland", "sudan", "london",
    }
    FULL_NAME_CORPUS_PHRASE_MIN_DOC_FREQ = 2
    SHORT_SURNAME_INITIAL_BACKOFF_MAX_DOCS = 250

    CUE_PHRASES = (
        "by",
        "author",
        "authors",
        "according to",
        "co authored",
        "coauthored",
        "prof",
        "professor",
        "dr ",
    )
    WEAK_CUE_PHRASES = {"by", "according to"}
    DIRECTIONAL_TOKENS = {"north", "south", "east", "west"}
    MONTH_TOKENS = {
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
    }
    AUTHOR_WORK_FOLLOWERS = {
        "study", "paper", "analysis", "review", "meta", "preprint", "manuscript",
        "article", "publication", "findings", "report", "work", "research", "dataset", "model",
    }
    INSTITUTION_FOLLOWERS = {
        "university", "college", "school", "hospital", "clinic", "institute", "institution",
        "center", "centre", "lab", "laboratory", "department", "press",
    }
    NON_NAME_VERB_FOLLOWERS = {
        "i", "you", "we", "they", "he", "she", "it", "me", "him", "her", "us", "them",
        "my", "your", "our", "their", "his", "hers", "its", "the", "a", "an",
        "to", "for", "how", "what", "when", "where", "why",
    }
    ELIDED_CLITIC_TOKENS = {"c", "d", "j", "l", "m", "n", "s", "t"}
    AUTHOR_REFERENCE_VERBS = {
        "argues", "argued",
        "claims", "claimed",
        "concludes", "concluded",
        "describes", "described",
        "discovers", "discovered",
        "estimates", "estimated",
        "examines", "examined",
        "explains", "explained",
        "finds", "found",
        "highlights", "highlighted",
        "identifies", "identified",
        "indicates", "indicated",
        "notes", "noted",
        "observes", "observed",
        "points", "pointed",
        "proposes", "proposed",
        "reports", "reported",
        "reveals", "revealed",
        "shows", "showed",
        "states", "stated",
        "suggests", "suggested",
        "writes", "wrote",
    }
    AUTHOR_CUE_NON_NAME_TOKENS = {
        "argue", "argues", "argued",
        "claim", "claims", "claimed",
        "conclude", "concludes", "concluded",
        "describe", "describes", "described",
        "discover", "discovers", "discovered",
        "estimate", "estimates", "estimated",
        "examine", "examines", "examined",
        "explain", "explains", "explained",
        "find", "finds", "found",
        "highlight", "highlights", "highlighted",
        "identify", "identifies", "identified",
        "indicate", "indicates", "indicated",
        "note", "notes", "noted",
        "observe", "observes", "observed",
        "point", "points", "pointed",
        "propose", "proposes", "proposed",
        "report", "reports", "reported",
        "reveal", "reveals", "revealed",
        "show", "shows", "showed",
        "state", "states", "stated",
        "suggest", "suggests", "suggested",
        "write", "writes", "wrote",
    }
    POSSESSIVE_NON_AUTHOR_FOLLOWERS = {
        "national", "government", "ministry", "health", "services", "service", "emergency",
        "medical", "public", "population", "economy", "policy", "press", "army",
    }
    POSSESSIVE_SKIP_TOKENS = STOP_WORDS.union(
        {
            "s", "recent", "new", "latest", "current", "first", "last", "early", "earlier", "later",
            "original", "full", "published", "preprint",
        }
    )
    AUTHOR_LIST_JOINERS = {"and", "or"}
    AUTHOR_LIST_WINDOW = 12
    LOCATION_PREPOSITIONS = {"across", "at", "from", "in", "near", "throughout", "within"}
    GREETING_TOKENS = {"hi", "hello", "hey", "dear"}
    SECOND_PERSON_TOKENS = {"you", "your", "yours", "u"}
    DIRECT_ADDRESS_FOLLOWERS = {"thanks", "thank", "please"}
    RAW_NAME_TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z'`.-]*")
    AUTHOR_PREFIX_SKIP_TOKENS = {"with"}
    CITATION_INITIALS_PATTERN = re.compile(
        r"(?i)\b(?P<surname>[A-Za-z][A-Za-z'`-]+)\s*,\s*(?P<initials>(?:[A-Za-z]\.\s*){1,4})"
    )
    COMPARATIVE_REFERENCE_PATTERNS = (
        r"echoing\s+the\s+findings\s+of",
        r"similar\s+to",
        r"in\s+line\s+with",
        r"consistent\s+with",
        r"as\s+reported\s+by",
        r"as\s+found\s+by",
        r"like",
    )
    SOURCE_ATTRIBUTION_PATTERNS = (
        r"shared\s+by",
        r"posted\s+by",
        r"sent\s+by",
        r"link\s+from",
        r"via",
        r"from",
        r"geteilt\s+von",
        r"link\s+von",
        r"gesendet\s+von",
        r"partage\s+par",
        r"lien\s+partage\s+par",
        r"envoye\s+par",
        r"compartilhado\s+por",
        r"compartilhado\s+pelo",
        r"enviado\s+por",
        r"compartido\s+por",
    )
    COMMON_ENGLISH_TOKENS = (
        set(top_n_list("en", COMMON_ENGLISH_TOKEN_LIMIT, wordlist="best"))
        if top_n_list is not None else set()
    )

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.root = _TrieNode()
        self.variant_to_papers: Dict[str, Set[str]] = {}
        self.variant_type: Dict[str, str] = {}
        self.paper_lookup: Dict[str, Dict[str, Any]] = {}
        self.journal_names: Set[str] = set()
        self.full_name_variant_blacklist: Set[str] = set()
        self.query_debug: Dict[str, Dict[str, Any]] = {}
        self._active_query_id = ""
        self._active_gold_id = ""
        author_config = config.get("components", {}).get("author_detector", {})
        self.candidate_reranker = ComponentCandidateReranker(
            config,
            author_config,
            "author_detector",
        )

    def _normalize_text(self, text: str) -> str:
        norm = str(text).lower()
        norm = (
            norm.replace("ã¸", "o")
            .replace("ã˜", "o")
            .replace("ã¶", "o")
            .replace("ã–", "o")
            .replace("ã¤", "a")
            .replace("ã„", "a")
            .replace("ã¼", "u")
            .replace("ãœ", "u")
            .replace("ã¦", "ae")
            .replace("ã†", "ae")
            .replace("å“", "oe")
            .replace("å’", "oe")
            .replace("ãÿ", "ss")
        )
        norm = norm.translate(self.SPECIAL_CHAR_TRANSLITERATIONS)
        norm = unicodedata.normalize("NFKD", norm)
        norm = norm.encode("ascii", "ignore").decode("ascii")
        norm = self.NON_WORD_PATTERN.sub(" ", norm)
        return self.MULTISPACE_PATTERN.sub(" ", norm).strip()

    def _tokens(self, text: str) -> List[str]:
        return self.TOKEN_PATTERN.findall(self._normalize_text(text))

    def _normalize_block_token_forms(self, token: str) -> Set[str]:
        t = str(token or "").strip().lower()
        if not t:
            return set()
        forms = {t}
        if len(t) > 4 and t.endswith("ies"):
            forms.add(t[:-3] + "y")
        if len(t) > 3 and t.endswith("es"):
            forms.add(t[:-2])
            forms.add(t[:-1])
            forms.add(t[:-2] + "e")
        if len(t) > 3 and t.endswith("s"):
            forms.add(t[:-1])
        return {f for f in forms if f}

    def _is_hard_blocked(self, text: str) -> bool:
        t = text.strip()
        if not t:
            return True
        if (
            t in self.AFFILIATION_BLACKLIST
            or t in self.journal_names
            or t in self.GEO_ENTITY_BLACKLIST
            or t in self.full_name_variant_blacklist
        ):
            return True

        toks = t.split()
        norm_forms = [self._normalize_block_token_forms(tok) for tok in toks]
        if any(any(form in self.AFFILIATION_BLACKLIST for form in forms) for forms in norm_forms):
            return True
        if any(any(form in self.journal_names for form in forms) for forms in norm_forms):
            return True
        if any(any(form in self.GEO_ENTITY_BLACKLIST for form in forms) for forms in norm_forms):
            return True
        if len(toks) == 2 and t in self.full_name_variant_blacklist:
            return True
        return False

    def _is_soft_blocked(self, text: str) -> bool:
        t = text.strip()
        if not t:
            return True
        if (
            t in self.BLOCKED_SURNAMES
            or t in self.NON_NAME_SINGLE_TOKENS
            or t in self.NON_NAME_ADJECTIVES
            or t in self.NON_NAME_COMMON_WORDS
            or t in self.CUSTOM_STOP_WORDS
        ):
            return True

        toks = t.split()
        norm_forms = [self._normalize_block_token_forms(tok) for tok in toks]
        if any(any(form in self.NON_NAME_SINGLE_TOKENS for form in forms) for forms in norm_forms):
            return True
        if any(any(form in self.NON_NAME_ADJECTIVES for form in forms) for forms in norm_forms):
            return True
        if any(any(form in self.NON_NAME_COMMON_WORDS for form in forms) for forms in norm_forms):
            return True
        if any(any(form in self.STOP_WORDS for form in forms) for forms in norm_forms):
            return True
        return False

    def _expand_first_name_variants(self, raw_first: str) -> List[List[str]]:
        raw_first = str(raw_first or "").strip()
        if not raw_first:
            return []

        variants: List[List[str]] = []
        seen: Set[Tuple[str, ...]] = set()

        def add_variant(tokens: List[str]):
            key = tuple(tokens)
            if not tokens or key in seen:
                return
            seen.add(key)
            variants.append(tokens)

        add_variant(self._tokens(raw_first))

        alias_match = self.PAREN_ALIAS_PATTERN.match(raw_first)
        if alias_match:
            base_toks = self._tokens(alias_match.group("base"))
            alias_toks = self._tokens(alias_match.group("alias"))
            add_variant(base_toks)
            add_variant(alias_toks)
            add_variant(base_toks + alias_toks)

        return variants

    def _parse_author_name_variants(self, author: str) -> List[Tuple[List[str], List[str], bool]]:
        author = str(author or "").strip()
        if not author:
            return []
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
            variants: List[Tuple[List[str], List[str], bool]] = [(toks[:-1], [toks[-1]], "-" in last_raw)]
            if len(toks) == 2:
                variants.append(([toks[0]], [toks[1]], "-" in last_raw))
            elif len(toks) == 3:
                # Support equivalent person forms like "James Leo C" and "Leo C James"
                # by keeping the edge tokens as the stable first/last core.
                variants.append(([toks[0]], [toks[1]], False))
                variants.append(([toks[1]], [toks[0]], False))
                variants.append(([toks[0]], [toks[2]], "-" in last_raw))
            deduped_variants: List[Tuple[List[str], List[str], bool]] = []
            seen_variant_keys: Set[Tuple[Tuple[str, ...], Tuple[str, ...], bool]] = set()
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

    def _is_collective_author_name(self, toks: List[str]) -> bool:
        return bool(toks) and toks[-1] in self.COLLECTIVE_AUTHOR_SUFFIXES

    def _is_duration_like_name(self, toks: List[str]) -> bool:
        if not toks:
            return False
        if len(toks) == 1:
            return toks[0] in self.TIME_UNIT_TOKENS
        if len(toks) == 2 and toks[1] in self.TIME_UNIT_TOKENS:
            return toks[0] in self.NUMBER_WORD_TOKENS or toks[0].isdigit()
        return False

    def _is_common_english_token(self, toks: List[str]) -> bool:
        return len(toks) == 1 and toks[0] in self.COMMON_ENGLISH_TOKENS

    def _create_name_variants(
        self,
        first_toks: List[str],
        last_toks: List[str],
        surname_hyphenated: bool = False,
    ) -> Set[Tuple[str, str]]:
        variants: Set[Tuple[str, str]] = set()
        if not last_toks:
            return variants

        surname_forms: List[str] = []
        surname_forms_for_full: List[str] = []
        for start in range(len(last_toks)):
            if surname_hyphenated and start > 0:
                continue
            surname_toks = last_toks[start:]
            surname = " ".join(surname_toks).strip()
            hyphenated_surname = "-".join(surname_toks) if surname_hyphenated and len(surname_toks) > 1 else ""
            if not surname:
                continue
            if not hyphenated_surname and len(surname_toks[-1]) < 2:
                continue
            if self._is_duration_like_name(surname_toks):
                continue
            if self._is_soft_blocked(surname) and not (hyphenated_surname and not self._is_soft_blocked(hyphenated_surname)):
                continue
            surname_forms_for_full.append(surname)
            if hyphenated_surname:
                surname_forms_for_full.append(hyphenated_surname)
            if not self._is_common_english_token(surname_toks) and (
                len(surname_toks[-1]) >= self.MIN_SURNAME_LEN
                or (hyphenated_surname and len(hyphenated_surname) >= self.MIN_SURNAME_LEN)
            ):
                surname_forms.append(surname)
                if hyphenated_surname:
                    surname_forms.append(hyphenated_surname)
        if not surname_forms_for_full:
            return variants

        surname_forms_for_full = list(dict.fromkeys(surname_forms_for_full))
        surname_forms = list(dict.fromkeys(surname_forms))

        # Allow a strong alias for the final component of a hyphenated surname
        # only when that component is sufficiently distinctive.
        if surname_hyphenated and len(last_toks) > 1:
            trailing_component = last_toks[-1]
            if (
                len(trailing_component) >= 6
                and not self._is_soft_blocked(trailing_component)
                and not self._is_common_english_token([trailing_component])
            ):
                surname_forms_for_full = list(dict.fromkeys(surname_forms_for_full + [trailing_component]))
                surname_forms = list(dict.fromkeys(surname_forms + [trailing_component]))

        if first_toks:
            first = " ".join(first_toks)
            initials = [tok[0] for tok in first_toks if tok]
            initial_forms: List[str] = []
            if initials:
                initial_forms.append(" ".join(initials[:1]))
                if len(initials) > 1:
                    initial_forms.append(" ".join(initials))
            initial_forms = list(dict.fromkeys(form for form in initial_forms if form))
            for surname in surname_forms_for_full:
                if len(first) > self.MIN_TOKEN_LEN:
                    full_forward = f"{first} {surname}"
                    full_reverse = f"{surname} {first}"
                    short_full = f"{first_toks[0]} {surname}"
                    short_reverse = f"{surname} {first_toks[0]}"
                    if not self._is_soft_blocked(full_forward) and not self._is_duration_like_name(full_forward.split()):
                        variants.add((full_forward, "full"))
                    if not self._is_soft_blocked(full_reverse) and not self._is_duration_like_name(full_reverse.split()):
                        variants.add((full_reverse, "full"))
                    if not self._is_soft_blocked(short_full) and not self._is_duration_like_name(short_full.split()):
                        variants.add((short_full, "full"))
                    if not self._is_soft_blocked(short_reverse) and not self._is_duration_like_name(short_reverse.split()):
                        variants.add((short_reverse, "full"))
                for initial_form in initial_forms:
                    initial_forward = f"{initial_form} {surname}"
                    initial_reverse = f"{surname} {initial_form}"
                    if not self._is_soft_blocked(initial_forward) and not self._is_duration_like_name(initial_forward.split()):
                        variants.add((initial_forward, "full"))
                    if not self._is_soft_blocked(initial_reverse) and not self._is_duration_like_name(initial_reverse.split()):
                        variants.add((initial_reverse, "full"))
        skip_collective_surnames = self._is_collective_author_name(last_toks)
        for surname in surname_forms:
            if skip_collective_surnames and self._is_collective_author_name(surname.split()):
                continue
            variants.add((surname, "surname"))
        return variants

    def _insert_variant(self, variant: str):
        toks = variant.split()
        node = self.root
        for tok in toks:
            nxt = node.children.get(tok)
            if nxt is None:
                nxt = _TrieNode()
                node.children[tok] = nxt
            node = nxt
        node.variants.append(variant)

    def set_collection(self, collection: Any):
        self.root = _TrieNode()
        self.variant_to_papers = {}
        self.variant_type = {}
        self.paper_lookup = {}
        self.journal_names = set()
        self.full_name_variant_blacklist = set()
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

            authors_field = str(paper.get("authors", "") or "")
            if not pid or not authors_field:
                continue

            raw_authors = [a.strip() for a in self.AUTHOR_SEP_PATTERN.split(authors_field) if a.strip()]
            for raw_author in raw_authors:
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
                if vtype == "full" and variant in self.full_name_variant_blacklist:
                    continue
                if variant not in self.variant_to_papers:
                    self.variant_to_papers[variant] = {pid}
                    self.variant_type[variant] = vtype
                    self._insert_variant(variant)
                else:
                    self.variant_to_papers[variant].add(pid)

        self.candidate_reranker.set_collection(collection)

    def _get_surname_signal_details(self, query: str, surname: str) -> Tuple[str, Optional[str], Optional[int]]:
        q_raw = str(query or "").lower()
        if re.search(rf"\b{re.escape(surname)}['\u2019]s\b", q_raw):
            q_tokens = self._tokens(query)
            for idx, tok in enumerate(q_tokens):
                if tok == surname:
                    return "possessive", None, idx
            return "possessive", None, None

        q_tokens = self._tokens(query)
        cue_token_sequences = [self._tokens(phrase) for phrase in self.CUE_PHRASES]
        for i in range(len(q_tokens)):
            for cue_phrase, cue_toks in zip(self.CUE_PHRASES, cue_token_sequences):
                if not cue_toks:
                    continue
                m = len(cue_toks)
                if q_tokens[i:i + m] != cue_toks:
                    continue
                surname_idx = i + m
                if surname in q_tokens[surname_idx:surname_idx + 1]:
                    return "cue_phrase", cue_phrase, surname_idx

        q_tokens = self._tokens(query)
        cue_token_sequences = [self._tokens(phrase) for phrase in self.CUE_PHRASES]
        for i in range(len(q_tokens)):
            for cue_phrase, cue_toks in zip(self.CUE_PHRASES, cue_token_sequences):
                if cue_phrase not in self.WEAK_CUE_PHRASES:
                    continue
                if not cue_toks:
                    continue
                m = len(cue_toks)
                if q_tokens[i:i + m] != cue_toks:
                    continue
                window = q_tokens[i + m:i + m + self.AUTHOR_LIST_WINDOW]
                if surname not in window or not any(tok in self.AUTHOR_LIST_JOINERS for tok in window):
                    continue
                surname_idx = i + m + window.index(surname)
                return "author_list", cue_phrase, surname_idx

        for idx in range(len(q_tokens) - 2):
            if q_tokens[idx] == surname and q_tokens[idx + 1] == "et" and q_tokens[idx + 2] == "al":
                return "et_al", None, idx

        for idx in range(len(q_tokens) - 1):
            if q_tokens[idx] == surname and q_tokens[idx + 1] in self.AUTHOR_REFERENCE_VERBS:
                return "author_verb", None, idx

        return "none", None, None

    def _passes_cue_phrase_context(
        self,
        query: str,
        query_tokens: List[str],
        surname: str,
        cue_phrase: Optional[str],
        surname_idx: Optional[int],
    ) -> bool:
        if cue_phrase is None or surname_idx is None:
            return True

        next_token = query_tokens[surname_idx + 1] if surname_idx + 1 < len(query_tokens) else None
        next_next_token = query_tokens[surname_idx + 2] if surname_idx + 2 < len(query_tokens) else None
        if next_token in self.INSTITUTION_FOLLOWERS:
            return False
        if cue_phrase in {"author", "authors"} and self._is_soft_blocked(surname):
            return False
        if cue_phrase in {"author", "authors"} and surname in self.AUTHOR_CUE_NON_NAME_TOKENS:
            return False

        if cue_phrase in self.WEAK_CUE_PHRASES:
            if surname in self.MONTH_TOKENS:
                return False
            if next_token in self.INSTITUTION_FOLLOWERS:
                return False
            if self._is_organization_context(query_tokens, surname_idx):
                return False
            if self._has_embedded_raw_token(query, cue_phrase, surname):
                return False
            if self._has_unmatched_hyphenated_following_name(query, surname):
                return False
            if surname in self.DIRECTIONAL_TOKENS and next_token in self.GEO_ENTITY_BLACKLIST:
                return False
            if next_token == "s" and next_next_token in self.POSSESSIVE_NON_AUTHOR_FOLLOWERS:
                return False
            if self._is_soft_blocked(surname) and not self._has_coordinated_author_list(query_tokens, surname_idx):
                return False
            if surname.endswith("ing") and next_token in self.NON_NAME_VERB_FOLLOWERS:
                return False
        elif cue_phrase in {"prof", "professor", "dr "}:
            if self._is_direct_address_title_context(query_tokens, cue_phrase, surname_idx):
                return False
            if self._is_source_attribution_title_context(query, cue_phrase, surname):
                return False
            if self._has_unmatched_titled_name(query, cue_phrase, surname):
                return False

        return True

    def _is_organization_context(self, query_tokens: List[str], surname_idx: Optional[int]) -> bool:
        if surname_idx is None:
            return False

        next_token = query_tokens[surname_idx + 1] if surname_idx + 1 < len(query_tokens) else None
        prev_token = query_tokens[surname_idx - 1] if surname_idx - 1 >= 0 else None
        prev_prev_token = query_tokens[surname_idx - 2] if surname_idx - 2 >= 0 else None

        if next_token in self.INSTITUTION_FOLLOWERS:
            return True
        if prev_token in {"clinic", "university", "hospital", "institute", "institution", "center", "centre", "school", "college", "lab", "laboratory"}:
            return True
        if prev_prev_token == "published" and prev_token == "by":
            return True
        if prev_prev_token == "study" and prev_token == "by":
            return True
        if prev_token in {"from", "at"} and next_token in self.INSTITUTION_FOLLOWERS:
            return True

        return False

    def _has_embedded_raw_token(self, query: str, cue_phrase: Optional[str], surname: str) -> bool:
        if cue_phrase is None:
            return False
        cue_pattern = re.escape(cue_phrase.strip())
        pattern = rf"(?i)\b{cue_pattern}\b[\s\W]*{re.escape(surname)}(?P<boundary>[-/])"
        return re.search(pattern, str(query or "")) is not None

    def _raw_name_forms(self, raw_token: str) -> Set[str]:
        raw = str(raw_token or "").strip().lower().strip(".,:;!?\"'()[]{}")
        if not raw:
            return set()
        forms = {self._normalize_text(raw)}
        hyphen_preserved = re.sub(r"[^a-z0-9-]", "", raw)
        if hyphen_preserved:
            forms.add(hyphen_preserved)
        return {form for form in forms if form}

    def _extract_cue_phrase_variants(self, query: str) -> Set[str]:
        q = str(query or "")
        if not q or not self.variant_to_papers:
            return set()

        extracted: Set[str] = set()
        cue_patterns = [re.escape(phrase.strip()) for phrase in self.CUE_PHRASES if phrase.strip()]
        cue_regex = re.compile(rf"(?i)\b(?:{'|'.join(cue_patterns)})\b")

        for match in cue_regex.finditer(q):
            tail = q[match.end(): match.end() + 80]
            raw_tokens = [tok for tok in self.RAW_NAME_TOKEN_PATTERN.findall(tail) if tok]
            while raw_tokens and raw_tokens[0].lower() in self.AUTHOR_PREFIX_SKIP_TOKENS:
                raw_tokens.pop(0)
            if len(raw_tokens) < 2:
                continue

            first_forms = self._raw_name_forms(raw_tokens[0])
            last_forms = self._raw_name_forms(raw_tokens[1])
            for last_form in last_forms:
                if last_form in self.variant_to_papers:
                    extracted.add(last_form)
                for first_form in first_forms:
                    combined_forward = f"{first_form} {last_form}"
                    if combined_forward in self.variant_to_papers:
                        extracted.add(combined_forward)

        return extracted

    def _extract_citation_style_variants(self, query: str) -> Set[str]:
        q = str(query or "")
        if not q or not self.variant_to_papers:
            return set()

        extracted: Set[str] = set()
        for match in self.CITATION_INITIALS_PATTERN.finditer(q):
            surname_forms = self._raw_name_forms(match.group("surname"))
            initials = [tok.lower() for tok in re.findall(r"[A-Za-z]", match.group("initials"))]
            if not surname_forms or not initials:
                continue

            initial_forms = [" ".join(initials[:1])]
            if len(initials) > 1:
                initial_forms.append(" ".join(initials))
            initial_forms = list(dict.fromkeys(form for form in initial_forms if form))

            for surname_form in surname_forms:
                if surname_form in self.variant_to_papers:
                    extracted.add(surname_form)
                for initial_form in initial_forms:
                    combined_forward = f"{surname_form} {initial_form}"
                    if combined_forward in self.variant_to_papers:
                        extracted.add(combined_forward)

        return extracted

    def _has_unmatched_hyphenated_following_name(self, query: str, surname: str) -> bool:
        pattern = rf"(?i)\b{re.escape(surname)}\b[\s\W]+(?P<tail>[A-Za-z][A-Za-z'`.]*(?:-[A-Za-z][A-Za-z'`.]*)+)"
        for match in re.finditer(pattern, str(query or "")):
            tail = self._normalize_text(match.group("tail"))
            if not tail:
                continue
            combined_forward = f"{surname} {tail}"
            combined_reverse = f"{tail} {surname}"
            if self.variant_type.get(combined_forward) == "full" or self.variant_type.get(combined_reverse) == "full":
                continue
            return True
        return False

    def _has_unmatched_titled_name(self, query: str, cue_phrase: Optional[str], surname: str) -> bool:
        if cue_phrase is None:
            return False

        cue_pattern = re.escape(cue_phrase.strip())
        pattern = rf"(?i)\b{cue_pattern}\b[\s\W]*(?P<first>{re.escape(surname)})\s+(?P<second>[A-Za-z][A-Za-z'`.-]*)"
        for match in re.finditer(pattern, str(query or "")):
            second = self._normalize_text(match.group("second"))
            if not second:
                continue
            combined_forward = f"{surname} {second}"
            combined_reverse = f"{second} {surname}"
            if self.variant_type.get(combined_forward) == "full" or self.variant_type.get(combined_reverse) == "full":
                continue
            return True
        return False

    def _is_direct_address_title_context(
        self,
        query_tokens: List[str],
        cue_phrase: Optional[str],
        surname_idx: Optional[int],
    ) -> bool:
        if cue_phrase not in {"prof", "professor", "dr "} or surname_idx is None:
            return False

        prefix = query_tokens[max(0, surname_idx - 3):surname_idx]
        if not prefix or not any(tok in self.GREETING_TOKENS for tok in prefix):
            return False

        follower_window = query_tokens[surname_idx + 1:surname_idx + 5]
        if not follower_window:
            return surname_idx <= 3

        first = follower_window[0]
        if first in self.SECOND_PERSON_TOKENS or first in self.DIRECT_ADDRESS_FOLLOWERS:
            return True
        if len(follower_window) >= 2 and first == "if" and follower_window[1] in self.SECOND_PERSON_TOKENS:
            return True
        if len(follower_window) >= 2 and first in {"have", "are", "can", "could", "would", "will", "did", "do"} and follower_window[1] in self.SECOND_PERSON_TOKENS:
            return True

        return surname_idx <= 3

    def _is_source_attribution_title_context(self, query: str, cue_phrase: Optional[str], surname: str) -> bool:
        if cue_phrase not in {"prof", "professor", "dr "}:
            return False

        normalized_query = self._normalize_text(query)
        title_token = self._normalize_text(cue_phrase)
        surname_token = self._normalize_text(surname)
        if not normalized_query or not title_token or not surname_token:
            return False

        for prefix_pattern in self.SOURCE_ATTRIBUTION_PATTERNS:
            pattern = rf"(?i)\b{prefix_pattern}\s+{re.escape(title_token)}\s+{re.escape(surname_token)}\b"
            if re.search(pattern, normalized_query):
                return True
        return False

    def _has_coordinated_author_list(self, query_tokens: List[str], surname_idx: Optional[int]) -> bool:
        if surname_idx is None:
            return False
        nearby = query_tokens[surname_idx + 1:surname_idx + 7]
        if not nearby:
            return False

        joiner_count = sum(1 for tok in nearby if tok in self.AUTHOR_LIST_JOINERS)
        if joiner_count == 0:
            return False

        candidate_count = 0
        for tok in nearby:
            if tok in self.AUTHOR_LIST_JOINERS or len(tok) < self.MIN_SURNAME_LEN:
                continue
            if tok == "s" or tok in self.AUTHOR_WORK_FOLLOWERS or tok in self.INSTITUTION_FOLLOWERS:
                continue
            if tok in self.POSSESSIVE_NON_AUTHOR_FOLLOWERS or tok in self.NON_NAME_VERB_FOLLOWERS:
                continue
            if self._is_hard_blocked(tok):
                continue
            candidate_count += 1

        return candidate_count >= 1

    def _passes_possessive_context(self, query_tokens: List[str], surname_idx: Optional[int]) -> bool:
        if surname_idx is None:
            return False
        for idx in range(surname_idx + 1, min(len(query_tokens), surname_idx + 5)):
            token = query_tokens[idx]
            if token in self.POSSESSIVE_SKIP_TOKENS:
                continue
            if token in self.POSSESSIVE_NON_AUTHOR_FOLLOWERS or token in self.INSTITUTION_FOLLOWERS:
                return False
            return token in self.AUTHOR_WORK_FOLLOWERS
        return False

    def _passes_author_verb_context(self, query_tokens: List[str], surname_idx: Optional[int]) -> bool:
        if surname_idx is None:
            return False
        prev_token = query_tokens[surname_idx - 1] if surname_idx - 1 >= 0 else None
        prev_prev_token = query_tokens[surname_idx - 2] if surname_idx - 2 >= 0 else None
        if prev_token in self.GEO_ENTITY_BLACKLIST:
            return False
        if prev_prev_token in self.LOCATION_PREPOSITIONS and prev_token not in self.STOP_WORDS:
            return False
        return True

    def _rank_candidates(
        self,
        query_tokens: List[str],
        candidate_ids: Set[str],
        matched_variants: Optional[Set[str]] = None,
    ) -> List[str]:
        query_token_set = set(query_tokens)
        matched_variants = matched_variants or set()
        scored: List[Tuple[str, int, int]] = []
        for pid in candidate_ids:
            paper = self.paper_lookup.get(pid, {})
            title = str(paper.get("title", "") or "")
            abstract = str(paper.get("abstract", "") or "")
            doc_tokens = set(self._tokens(f"{title} {abstract}"))
            overlap_score = len(query_token_set.intersection(doc_tokens))
            # Count distinct "person keys" rather than raw variants so that
            # full-name variants and their initial-backoff forms don't get double credit
            # (e.g. "john ioannidis" + "j ioannidis" should count as 1).
            matched_keys: Set[Tuple[str, str]] = set()
            for variant in matched_variants:
                if pid not in self.variant_to_papers.get(variant, set()):
                    continue
                key = self._variant_person_key(variant)
                if key is not None:
                    matched_keys.add(key)
            variant_coverage = len(matched_keys)
            scored.append((pid, variant_coverage, overlap_score))

        scored.sort(key=lambda item: item[0])
        scored.sort(key=lambda item: item[2], reverse=True)
        scored.sort(key=lambda item: item[1], reverse=True)
        return [pid for pid, _, _ in scored]

    def _candidate_match_stats(
        self,
        query_tokens: List[str],
        paper_id: str,
        matched_variants: Optional[Set[str]] = None,
    ) -> Tuple[int, int]:
        query_token_set = set(query_tokens)
        matched_variants = matched_variants or set()
        paper = self.paper_lookup.get(paper_id, {})
        title = str(paper.get("title", "") or "")
        abstract = str(paper.get("abstract", "") or "")
        doc_tokens = set(self._tokens(f"{title} {abstract}"))
        overlap_score = len(query_token_set.intersection(doc_tokens))

        matched_keys: Set[Tuple[str, str]] = set()
        for variant in matched_variants:
            if paper_id not in self.variant_to_papers.get(variant, set()):
                continue
            key = self._variant_person_key(variant)
            if key is not None:
                matched_keys.add(key)
        variant_coverage = len(matched_keys)
        return variant_coverage, overlap_score

    def _candidate_distinctive_overlap_score(
        self,
        query_tokens: List[str],
        paper_id: str,
        matched_variants: Optional[Set[str]] = None,
    ) -> int:
        matched_variants = matched_variants or set()
        matched_variant_tokens = {
            tok
            for variant in matched_variants
            for tok in str(variant or "").strip().split()
        }
        paper = self.paper_lookup.get(paper_id, {})
        title = str(paper.get("title", "") or "")
        abstract = str(paper.get("abstract", "") or "")
        doc_tokens = set(self._tokens(f"{title} {abstract}"))

        score = 0
        for tok in set(query_tokens):
            if tok in matched_variant_tokens or tok in self.AFFILIATION_BLACKLIST or tok in self.STOP_WORDS:
                continue
            if tok not in doc_tokens:
                continue
            if tok.isdigit():
                score += 3
            elif len(tok) >= 4:
                score += 2
            else:
                score += 1
        return score

    def _variant_person_key(self, variant: str) -> Optional[Tuple[str, str]]:
        """
        Canonicalize a matched variant into a (surname, initial) key.
        This intentionally groups full names and initial forms for the same person.
        """
        toks = str(variant or "").strip().split()
        if not toks:
            return None
        if len(toks) == 1:
            return (toks[0], "")
        if len(toks) == 2:
            a, b = toks
            if len(a) == 1 and len(b) > 1:
                return (b, a)
            if len(b) == 1 and len(a) > 1:
                return (a, b)
            a_is_surname = self.variant_type.get(a) == "surname"
            b_is_surname = self.variant_type.get(b) == "surname"
            if a_is_surname and not b_is_surname:
                return (a, b[0] if b else "")
            if b_is_surname and not a_is_surname:
                return (b, a[0] if a else "")
            # Fallback: treat "first surname" order as the common case.
            return (b, a[0] if a else "")

        # For longer forms, try to identify the surname token via the indexed surname set.
        surname = None
        for tok in reversed(toks):
            if self.variant_type.get(tok) == "surname":
                surname = tok
                break
        if surname is None:
            surname = toks[-1]
        initial = ""
        for tok in toks:
            if tok != surname and tok:
                initial = tok[0]
                break
        return (surname, initial)

    def _reconcile_reranked_candidates(
        self,
        query_tokens: List[str],
        base_ranked: List[str],
        reranked: List[str],
        matched_variants: Set[str],
    ) -> List[str]:
        if not base_ranked or not reranked or base_ranked[0] == reranked[0]:
            return reranked

        person_keys = {self._variant_person_key(v) for v in matched_variants}
        person_keys.discard(None)
        if len(person_keys) != 1:
            return reranked

        base_top = base_ranked[0]
        reranked_top = reranked[0]
        base_coverage, base_overlap = self._candidate_match_stats(query_tokens, base_top, matched_variants)
        reranked_coverage, reranked_overlap = self._candidate_match_stats(query_tokens, reranked_top, matched_variants)
        base_distinctive_overlap = self._candidate_distinctive_overlap_score(query_tokens, base_top, matched_variants)
        reranked_distinctive_overlap = self._candidate_distinctive_overlap_score(query_tokens, reranked_top, matched_variants)

        # If both top documents are supported by the same author evidence, keep the one
        # with stronger distinctive literal query overlap from being displaced by the semantic reranker.
        if (
            base_coverage == reranked_coverage
            and (
                base_distinctive_overlap > reranked_distinctive_overlap
                or (
                    base_distinctive_overlap == reranked_distinctive_overlap
                    and base_overlap > reranked_overlap
                )
            )
        ):
            return [base_top] + [pid for pid in reranked if pid != base_top]
        return reranked

    def _find_variants_in_query(self, query_tokens: List[str]) -> Set[str]:
        found: Set[str] = set()
        n = len(query_tokens)
        for i in range(n):
            node = self.root
            for j in range(i, n):
                node = node.children.get(query_tokens[j])
                if node is None:
                    break
                if node.variants:
                    found.update(node.variants)
        return found

    def _full_variant_surname_idx(self, query_tokens: List[str], variant: str) -> Optional[int]:
        vtoks = str(variant or "").strip().split()
        if not vtoks:
            return None
        n = len(query_tokens)
        m = len(vtoks)
        for i in range(n - m + 1):
            if query_tokens[i:i + m] == vtoks:
                return i + m - 1
        return None

    def _initial_surname_form(self, variant: str) -> Optional[Tuple[str, str]]:
        """
        Returns (form, surname) for ambiguous 2-token "initial surname" or "surname initial" variants.
        These are higher false-positive risk because single-letter initials can come from acronyms
        or tokenization artifacts (e.g. "J&J. real-world" -> "j j real world" contains "j real").
        """
        toks = str(variant or "").strip().split()
        if len(toks) != 2:
            return None
        a, b = toks
        if len(a) == 1 and len(b) >= self.MIN_SURNAME_LEN:
            return "forward", b
        if len(b) == 1 and len(a) >= self.MIN_SURNAME_LEN:
            return "reverse", a
        return None

    def _passes_initial_surname_context(self, query: str, query_tokens: List[str], variant: str) -> bool:
        form = self._initial_surname_form(variant)
        if form is None:
            return True
        _, surname = form

        # Reuse the surname-only signal logic as a conservative gate:
        # accept only when the surname appears in an explicit author-like context.
        signal_type, cue_phrase, surname_idx = self._get_surname_signal_details(query, surname)
        if signal_type == "none":
            return False
        if self._is_organization_context(query_tokens, surname_idx):
            return False
        if signal_type in {"cue_phrase", "author_list"} and not self._passes_cue_phrase_context(
            query, query_tokens, surname, cue_phrase, surname_idx
        ):
            return False
        if signal_type == "possessive" and not self._passes_possessive_context(query_tokens, surname_idx):
            return False
        if signal_type == "et_al" and self._is_comparative_reference_context(query, surname):
            return False
        if signal_type == "author_verb" and not self._passes_author_verb_context(query_tokens, surname_idx):
            return False
        return True

    def _is_raw_query_acronym_match(self, query: str, variant: str) -> bool:
        token = str(variant or "").strip()
        if not token or " " in token or len(token) < 3:
            return False
        pattern = self.RAW_UPPER_TOKEN_PATTERN.format(token=re.escape(token))
        for match in re.finditer(pattern, str(query or ""), flags=re.IGNORECASE):
            raw_token = match.group(0)
            if raw_token.isupper():
                return True
        return False

    def _is_contraction_fragment_full_match(self, query: str, variant: str) -> bool:
        toks = str(variant or "").strip().split()
        if len(toks) != 2 or len(toks[0]) != 1:
            return False
        initial, surname = toks
        pattern = rf"(?i)[A-Za-z]+['\u2019]{re.escape(initial)}\s+{re.escape(surname)}\b"
        return re.search(pattern, str(query or "")) is not None

    def _is_elided_clitic_fragment_full_match(self, query: str, variant: str) -> bool:
        toks = str(variant or "").strip().split()
        if len(toks) != 2 or len(toks[0]) != 1:
            return False
        initial, surname = toks
        if initial not in self.ELIDED_CLITIC_TOKENS:
            return False
        pattern = rf"(?i)\b{re.escape(initial)}['\u2019]{re.escape(surname)}\b"
        return re.search(pattern, str(query or "")) is not None

    def _is_possessive_fragment_full_match(self, query: str, variant: str) -> bool:
        toks = str(variant or "").strip().split()
        if len(toks) != 2 or toks[1] != "s":
            return False
        stem = toks[0]
        pattern = rf"(?i)\b{re.escape(stem)}['\u2019]s\b"
        return re.search(pattern, str(query or "")) is not None

    def _is_comparative_reference_context(self, query: str, surname: str) -> bool:
        q = str(query or "")
        if not q:
            return False

        surname_pattern = re.escape(surname)
        for prefix_pattern in self.COMPARATIVE_REFERENCE_PATTERNS:
            pattern = rf"(?i){prefix_pattern}\s+{surname_pattern}\s+et\s+al\b"
            if re.search(pattern, q):
                return True

        trailing_patterns = (
            rf"(?i)\b{surname_pattern}\s+et\s+al\b.{0,80}?\balso\s+found\b",
            rf"(?i)\b{surname_pattern}\s+et\s+al\b.{0,80}?\bfound\b",
            rf"(?i)\b{surname_pattern}\s+et\s+al\b.{0,80}?\breported\b",
        )
        return any(re.search(pattern, q) for pattern in trailing_patterns)

    def _passes_short_surname_initial_backoff_context(
        self,
        query: str,
        query_tokens: List[str],
        surname: str,
        initial_variant: str,
    ) -> bool:
        """
        Allow initial backoff for short surnames (e.g. "fox") only when the query
        provides strong author evidence for that surname, and the initial variant
        isn't overly frequent (to avoid blowing up candidates for "s lee", etc.).
        """
        if not query:
            return False
        signal_type, cue_phrase, surname_idx = self._get_surname_signal_details(query, surname)
        if signal_type == "none":
            return False
        if self._is_organization_context(query_tokens, surname_idx):
            return False

        # For short surnames we require "et al" or a strong cue (dr/prof/author),
        # not weak attributions like "by"/"according to".
        if signal_type == "et_al":
            pass
        elif signal_type in {"cue_phrase", "author_list"} and cue_phrase and cue_phrase not in self.WEAK_CUE_PHRASES:
            pass
        else:
            return False

        if len(self.variant_to_papers.get(initial_variant, set())) > self.SHORT_SURNAME_INITIAL_BACKOFF_MAX_DOCS:
            return False
        return True

    def _expand_full_variants_with_initial_backoff(self, query: str, query_tokens: List[str], variants: Set[str]) -> Set[str]:
        expanded = set(variants)
        for variant in list(variants):
            if self.variant_type.get(variant) != "full":
                continue
            toks = variant.split()
            if len(toks) == 2:
                first, second = toks
                if len(first) > 1:
                    initial_variant = f"{first[0]} {second}"
                    if initial_variant in self.variant_to_papers and (
                        len(second) >= self.MIN_SURNAME_LEN
                        or self._passes_short_surname_initial_backoff_context(query, query_tokens, second, initial_variant)
                    ):
                        expanded.add(initial_variant)
                if len(second) > 1:
                    reverse_initial_variant = f"{first} {second[0]}"
                    if reverse_initial_variant in self.variant_to_papers and (
                        len(first) >= self.MIN_SURNAME_LEN
                        or self._passes_short_surname_initial_backoff_context(query, query_tokens, first, reverse_initial_variant)
                    ):
                        expanded.add(reverse_initial_variant)
            elif len(toks) == 3:
                first, middle, last = toks
                if len(last) >= 6:
                    alias_forward = f"{first} {last}"
                    alias_reverse = f"{last} {first}"
                    if alias_forward in self.variant_to_papers:
                        expanded.add(alias_forward)
                    if alias_reverse in self.variant_to_papers:
                        expanded.add(alias_reverse)
        return expanded

    def process(self, query: str, collection: Any, dataset: str = "test") -> Optional[List[str]]:
        q_tokens = self._tokens(query)
        if not q_tokens or not self.variant_to_papers:
            return None
        active_query_id = str(getattr(self, "_active_query_id", "") or "")

        found_raw = self._find_variants_in_query(q_tokens)
        cue_extracted_variants = self._extract_cue_phrase_variants(query)
        citation_extracted_variants = self._extract_citation_style_variants(query)
        found_raw.update(cue_extracted_variants)
        found_raw.update(citation_extracted_variants)
        if not found_raw:
            return None

        found: Set[str] = set()
        coordinated_surname_variants: Set[str] = set()
        rejected: List[Tuple[str, str]] = []
        for variant in found_raw:
            papers = self.variant_to_papers.get(variant, set())
            if not papers:
                rejected.append((variant, "no_papers"))
                continue
            if self._is_hard_blocked(variant):
                continue

            if variant in cue_extracted_variants:
                title_surname = variant.split()[-1] if variant else ""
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
                if self._is_organization_context(q_variant_tokens, surname_idx):
                    rejected.append((variant, "organization_context"))
                    continue
                found.add(variant)
                continue

            if variant in citation_extracted_variants:
                found.add(variant)
                continue

            if self.variant_type.get(variant, "surname") == "surname":
                if self._is_raw_query_acronym_match(query, variant):
                    rejected.append((variant, "uppercase_acronym"))
                    continue
                signal_type, cue_phrase, surname_idx = self._get_surname_signal_details(query, variant)
                if signal_type == "none":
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
                if signal_type not in {"cue_phrase", "et_al"} and self._is_soft_blocked(variant):
                    rejected.append((variant, "soft_blocked"))
                    continue
            elif self._is_contraction_fragment_full_match(query, variant):
                rejected.append((variant, "contraction_fragment"))
                continue
            elif self._is_possessive_fragment_full_match(query, variant):
                rejected.append((variant, "possessive_fragment"))
                continue
            elif self._is_elided_clitic_fragment_full_match(query, variant):
                rejected.append((variant, "elided_clitic_fragment"))
                continue

            if self.variant_type.get(variant) == "full":
                surname_idx = self._full_variant_surname_idx(q_tokens, variant)
                if self._is_organization_context(q_tokens, surname_idx):
                    rejected.append((variant, "organization_context"))
                    continue

            if (
                self.variant_type.get(variant) == "full"
                and not self._passes_initial_surname_context(query, q_tokens, variant)
            ):
                rejected.append((variant, "initial_surname_context"))
                continue

            found.add(variant)

        if not found:
            return None

        full_variants = [variant for variant in found if self.variant_type.get(variant) == "full"]
        if full_variants:
            original_full_variants = set(full_variants)
            found_for_matching = self._expand_full_variants_with_initial_backoff(query, q_tokens, original_full_variants)
            found_for_matching.update(v for v in coordinated_surname_variants if v in found)
        else:
            original_full_variants = set()
            found_for_matching = set(found)

        matching_papers: Optional[Set[str]] = None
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
        reranked = self.candidate_reranker.rerank(query, ranked, collection, dataset=dataset)
        return self._reconcile_reranked_candidates(q_tokens, ranked, reranked, found_for_matching)

    def process_without_threshold(self, query: str, collection: Any, dataset: str = "test") -> Optional[List[str]]:
        return self.process(query, collection, dataset=dataset)

    def calculate_similarity(self, query: str, collection: Any, target_paper_id: str, dataset: str = "test") -> float:
        return 1.0
