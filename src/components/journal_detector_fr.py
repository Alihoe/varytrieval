import re
import unicodedata
from typing import Any, Dict, List, Optional, Set
try:
    from wordfreq import top_n_list
except ImportError:
    top_n_list = None
from .base_component import BaseComponent
from .journal_detector_aliases import DATASET_DERIVED_CANONICAL_JOURNAL_ALIASES
from src.utils.candidate_reranker import ComponentCandidateReranker


COMMON_ENGLISH_TOKENS = set(top_n_list("en", 10000, wordlist="best")) if top_n_list is not None else set()
COMMON_FRENCH_TOKENS = set(top_n_list("fr", 10000, wordlist="best")) if top_n_list is not None else set()


class _TrieNode:
    __slots__ = ("children", "journals")

    def __init__(self):
        self.children = {}
        self.journals = []


class JournalDetectorFr(BaseComponent):
    TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
    MULTISPACE_PATTERN = re.compile(r"\s+")
    HANDLE_PATTERN = re.compile(r"(?<!\w)@[a-z0-9_]+")
    MAX_MATCHED_JOURNALS = 2
    FRENCH_CHAR_REPLACEMENTS = str.maketrans({
        "à": "a",
        "â": "a",
        "ä": "a",
        "á": "a",
        "ç": "c",
        "è": "e",
        "é": "e",
        "ê": "e",
        "ë": "e",
        "ì": "i",
        "î": "i",
        "ï": "i",
        "í": "i",
        "ò": "o",
        "ô": "o",
        "ö": "o",
        "ó": "o",
        "ù": "u",
        "û": "u",
        "ü": "u",
        "ú": "u",
        "ÿ": "y",
        "œ": "oe",
        "æ": "ae",
    })
    FRENCH_CHAR_REPLACEMENTS = str.maketrans({
        "\u00e0": "a",
        "\u00e2": "a",
        "\u00e4": "a",
        "\u00e1": "a",
        "\u00e7": "c",
        "\u00e8": "e",
        "\u00e9": "e",
        "\u00ea": "e",
        "\u00eb": "e",
        "\u00ec": "i",
        "\u00ee": "i",
        "\u00ef": "i",
        "\u00ed": "i",
        "\u00f2": "o",
        "\u00f4": "o",
        "\u00f6": "o",
        "\u00f3": "o",
        "\u00f9": "u",
        "\u00fb": "u",
        "\u00fc": "u",
        "\u00fa": "u",
        "\u00ff": "y",
        "\u0153": "oe",
        "\u00e6": "ae",
    })
    PIPELINE_PHRASES = (
        "published in",
        "released in",
        "appeared in",
        "reported in",
        "study in",
        "paper in",
        "article in",
        "preprint in",
        "review in",
        "publie dans",
        "publiee dans",
        "publiees dans",
        "paru dans",
        "parue dans",
        "parues dans",
        "apparu dans",
        "apparue dans",
        "rapporte dans",
        "rapportee dans",
        "etude dans",
        "article dans",
        "prepublication dans",
        "preprint dans",
        "revue dans",
    )
    CITATION_MARKERS = (
        "pubmed",
        "pmid",
        "doi",
        "nih",
        "pmc",
        "medrxiv",
        "biorxiv",
        "volume",
        "issue",
        "vol.",
        "vol ",
        "tome",
        "numero",
        "no.",
        "no ",
        "fascicule",
    )
    TOKEN_SCOPED_CITATION_MARKERS = {
        "pmid",
        "doi",
        "medrxiv",
        "biorxiv",
        "vol",
        "tome",
        "numero",
        "no",
        "fascicule",
    }
    RISKY_JOURNAL_CITATION_WINDOW = 4
    FAMILY_EXPANSIONS = {
        "bmj": ["bmj", "archives disease in childhood", "british journal sports medicine", "gut", "journal medical ethics"],
        "lancet": ["lancet", "eclinicalmedicine", "ebiomedicine"],
        "jama": ["jama"],
        "health affairs": ["health affairs", "health affairs forefront"],
        "journal virology": ["journal virology", "virology journal"],
        "pediatrics": ["pediatrics"],
        "science": ["science", "science advances"],
        "nature": ["nature", "scientific reports", "cell discovery", "cell research", "communications biology", "humanities and social sciences communications"],
        "n engl j med": ["n engl j med"],
        "ecology evolution": ["ecology evolution", "frontiers in ecology evolution"],
        "journal neurology": [
            "journal neurology",
            "journal neurology neurosurgery psychiatry",
        ],
        "cmaj": ["cmaj"],
        "medrxiv": ["medrxiv"],
        "biorxiv": ["biorxiv"],
    }
    CANONICAL_JOURNAL_ALIASES = {
        "bmj": {
            "bmj",
            "british medical journal",
            "bmj british medical journal online",
            "british medical journal online",
            "bmj clinical research ed",
            "british medical journal clinical research ed",
        },
        "bmj open gastroenterology": {
            "bmj open gastroenterol",
            "bmj open gastroenterology",
        },
        "clinical microbiology infectious diseases": {
            "journal clinical microbiology",
            "j clin microbiol",
            "europe journal clinical microbiology infectious diseases",
            "eur j clin microbiol infect dis",
            "european journal clinical microbiology infectious diseases",
            "european journal of clinical microbiology infectious diseases",
        },
        "ajr am journal roentgenol": {
            "ajr am journal roentgenol",
            "ajr am j roentgenol",
            "ajr american journal roentgenology",
            "ajr american journal of roentgenology",
        },
        "nutrition reviews": {
            "nutrition reviews",
            "nutr rev",
            "nutr reviews",
        },
        "health affairs": {
            "health affairs",
        },
        "health affairs forefront": {
            "health affairs forefront",
            "forefront group",
        },
        "scientific reports": {
            "scientific reports",
            "sci rep",
            "science rep",
        },
        "n engl j med": {
            "nejm",
            "n engl j med",
            "n engl j med.",
            "n. engl. j. med",
            "n. engl. j. med.",
            "new england journal of medicine",
            "the new england journal of medicine",
        },
        "cell reports medicine": {
            "cell reports medicine",
            "cell rep med",
            "cell rep medicine",
        },
        "journal medical virology": {
            "journal medical virology",
            "journal medicine virology",
            "j med virol",
        },
        "biorxiv": {
            "biorxiv",
            "biorxiv cold spring harbor laboratory",
        },
        "medrxiv": {
            "medrxiv",
            "medrxiv cold spring harbor laboratory",
        },
        "authorea": {
            "authorea",
            "authorea authorea",
        },
        "arxiv": {
            "arxiv",
            "arxiv cornell university",
        },
        "research square": {
            "research square",
            "research square research square",
        },
        "journal virology": {
            "journal of virology",
            "journal virology",
        },
        "virology journal": {
            "virology journal",
        },
        "pediatrics": {
            "pediatrics",
            "journal of pediatrics",
            "journal pediatrics",
            "the journal of pediatrics",
        },
        **DATASET_DERIVED_CANONICAL_JOURNAL_ALIASES,
    }
    JOURNAL_TOKEN_DROP = {
        "of", "the", "and",
        "de", "du", "des", "la", "le", "les", "d", "l",
        "un", "une", "au", "aux", "et",
    }
    FAMILY_GENERIC_TOKENS = {"lancet", "journal", "health", "medicine", "medical", "open", "network", "revue"}
    JOURNAL_TOKEN_EQUIVS = {
        "j": "journal",
        "n": "new",
        "engl": "england",
        "eng": "england",
        "int": "international",
        "intl": "international",
        "intern": "internal",
        "med": "medicine",
        "meds": "medicine",
        "brief": "bioinformatics",
        "bioinform": "bioinformatics",
        "microbiol": "microbiology",
        "microbiol.": "microbiology",
        "immunol": "immunology",
        "epidemiol": "epidemiology",
        "cardiol": "cardiology",
        "neurol": "neurology",
        "neurosci": "neuroscience",
        "ophthalmol": "ophthalmology",
        "psychiatry": "psychiatry",
        "psychiatric": "psychiatry",
        "infect": "infectious",
        "dis": "diseases",
        "soc": "society",
        "sci": "science",
        "adv": "advances",
        "commun": "communications",
        "nat": "nature",
        "rev": "reviews",
        "respir": "respiratory",
        "glob": "global",
        "reg": "regional",
        "eur": "europe",
        "european": "europe",
        "netw": "network",
        "ann": "annals",
        "virol": "virology",
        "microbe": "microbe",
        "transl": "translational",
        "clin": "clinical",
        "environ": "environmental",
        "res": "research",
        "pediatr": "pediatrics",
        "pediat": "pediatrics",
        "pediatrs": "pediatrics",
        "crit": "critical",
        "care": "care",
        "mol": "molecular",
        "fr": "france",
        "franc": "france",
    }
    BLOCKED_JOURNAL_WORDS = {
        "in vivo", "inflammation", "immunity", "public health", "global health", "microbiome", "nutrients",
        "hepatology", "gut", "radiology", "transfusion", "virology", "multiple sclerosis", "pathogens",
        "placenta", "headache", "microorganisms", "neurology", "epidemics", "hypertension", "hippocampus",
        "virulence", "neuron", "pediatrics", "dna repair", "tobacco control", "systematic reviews",
        "ophthalmology", "pathophysiology", "cancer cell", "transplantation", "epidemiology",
        "neuropsychopharmacology", "scientific reports", "sports medicine", "bone marrow transplant",
        "current biology", "drug and alcohol dependence", "nitric oxide", "brain injury",
        "health policy", "amino acids", "leukemia", "resuscitation", "gut microbes",
        "atherosclerosis", "critical care medicine", "bioinformatics", "clinical infectious diseases",
        "metabolites", "seizure", "endocrine", "diabetes care", "biomedicines",
        "cell metabolism", "respiration", "antiviral therapy", "immunobiology", "indoor air", "policing",
        "criminology", "psychological science",
        "sante", "medecine", "clinique", "sante publique", "immunologie", "epidemiologie",
        "neurologie", "radiologie", "virologie", "pediatrie", "recherche",
    }
    AMBIGUOUS_ONE_WORD_JOURNALS = {
        "aging", "aids", "allergy", "angiogenesis", "animals", "antioxidants", "antiquity", "atmosphere",
        "biology", "bioscience", "blood", "brain", "cancer", "cell", "cells", "circulation", "climate",
        "communication", "diabetes", "diagnostics", "diseases", "drugs", "earth", "endocrine",
        "epidemics", "epidemiology", "evolution", "eye", "foods", "genes", "genetics", "gut", "health",
        "headache", "healthcare", "hepatology", "heart", "immunity", "immunology", "infection", "inflammation",
        "life", "plants", "politics", "sensors", "sleep", "small", "temperature", "trials", "vision", "water",
        "bioethics", "children", "development", "ecology", "lung", "medicine", "memory",
        "metabolites", "microbiome", "microorganisms", "nature", "neurology", "nutrients",
        "nutrition", "obesity", "ophthalmology", "pain", "parasite", "pathogens",
        "pediatrics", "placenta", "radiology", "respiration", "resuscitation", "science",
        "seizure", "shock", "spine", "stroke", "structure", "sustainability",
        "transfusion", "transplantation", "vaccine", "vaccines", "virulence", "viruses",
        "work",
        "sante", "medecine", "nature", "recherche", "clinique", "soins", "environnement",
        "synthese", "terrain", "enquete", "representation", "reperes", "traces", "vacarme",
    }
    COMMON_WORDS = {
        "the", "and", "for", "with", "that", "this", "from", "there", "were", "which", "would", "these",
        "other", "about", "their", "first", "after", "could", "because", "where", "those", "being", "while",
        "since", "through", "between", "study", "paper", "research", "covid", "covid19", "sars", "virus",
        "disease", "health", "medical", "clinical", "science", "medicine", "human", "model", "analysis",
        "review", "data", "effect", "results", "journal", "report",
        "de", "du", "des", "la", "le", "les", "un", "une", "et", "ou", "avec", "pour", "sur",
        "dans", "au", "aux", "en", "par", "chez", "ce", "cette", "ces", "leur", "leurs", "ses",
        "etude", "article", "recherche", "sante", "medecine", "medical", "clinique",
        "science", "analyse", "rapport", "resultats", "donnees", "revue", "publication",
    }
    GENERIC_DISCIPLINE_TOKENS = {
        "cardiology", "care", "clinical", "critical", "current", "disease", "diseases",
        "endocrinology", "epidemiology", "experimental", "family", "gynecology", "health",
        "hematology", "hepatology", "human", "immunology", "infectious", "medicine",
        "microbiology", "modern", "neurology", "obesity", "obstetrics", "oncology",
        "ophthalmology", "pathology", "pediatrics", "perinatology", "pharmacology",
        "physical", "preventive", "psychiatry", "psychology", "radiology", "respiratory",
        "rheumatology", "surgery", "therapy", "virology",
        "sante", "medecine", "medical", "clinique", "scientifique", "recherche",
        "epidemiologie", "immunologie", "neurologie", "radiologie", "virologie", "pediatrie",
        "psychologie", "psychiatrie", "therapie", "chirurgie", "soins", "publique",
    }
    JOURNAL_CONTEXT_NOUNS = {
        "blog",
        "blogs",
        "commission",
        "editor",
        "editors",
        "editorial",
        "editorials",
        "interview",
        "interviews",
        "letter",
        "letters",
        "lettre",
        "lettres",
        "news",
        "actualites",
        "entretien",
        "entretiens",
        "podcast",
        "podcasts",
        "statement",
        "statements",
        "declaration",
        "declarations",
        "communique",
        "communiques",
    }
    RISKY_TWO_WORD_JOURNALS = {
        "academic medicine",
        "applied energy",
        "art history",
        "climate policy",
        "clinical medicine",
        "clinical nutrition",
        "cognitive science",
        "energy policy",
        "environmental health",
        "environmental politics",
        "food chemistry",
        "current psychology",
        "critical care",
        "demographic research",
        "educational review",
        "environmental research",
        "family practice",
        "global policy",
        "health economics",
        "health expectations",
        "health physics",
        "health place",
        "health security",
        "healthcare policy",
        "heart rhythm",
        "human reproduction",
        "injury prevention",
        "internal medicine",
        "language policy",
        "management science",
        "marine policy",
        "medical care",
        "molecular medicine",
        "one health",
        "open medicine",
        "pain medicine",
        "pediatric research",
        "palliative medicine",
        "physics today",
        "plant physiology",
        "political analysis",
        "physical therapy",
        "preventive medicine",
        "psychological medicine",
        "psychiatry research",
        "public health",
        "qualitative research",
        "research policy",
        "research evaluation",
        "respiratory research",
        "risk analysis",
        "science communication",
        "science education",
        "science studies",
        "social epistemology",
        "mise point",
        "transport policy",
        "virus research",
        "world development",
    }
    NEXT_TOKEN_STOP = {
        "the", "a", "an", "and", "of", "for", "to", "in", "on", "at", "with", "by", "from",
        "de", "du", "des", "la", "le", "les", "un", "une", "au", "aux", "en", "dans", "sur",
    }
    EXPLICIT_JOURNAL_LABEL_PREFIXES = (
        "journal",
        "the journal",
        "revue",
        "la revue",
        "le journal",
        "le periodique",
        "la publication",
    )
    EXPLICIT_JOURNAL_PREPOSITIONAL_PREFIXES = (
        "in journal",
        "in the journal",
        "dans la revue",
        "dans le journal",
        "dans le periodique",
        "dans la publication",
        "au journal",
    )
    COMPARATIVE_PRECEDING_TOKENS = {"than"}
    CONTEXT_PRECEDING_TOKENS = {
        "editor", "editors", "editorial",
        "editeur", "editeurs", "redacteur", "redacteurs", "redaction",
    }
    PREPRINT_TERMS = {"preprint", "prepublication"}
    PREPRINT_POSTED_TERMS = {"posted", "depose", "deposee", "poste", "postee"}
    PREPRINT_PUBLISHED_TERMS = {"published", "publie", "publiee", "publiees", "paru", "parue", "parues"}
    PREPRINT_PREPOSITIONS = {"on", "in", "dans", "sur", "au", "en"}
    PREPRINT_SERVER_JOURNAL_KEYS = {
        "children",
        "pubmed",
        "ssrn electronic journal",
        "authorea",
        "authorea authorea",
        "arxiv",
        "arxiv cornell university",
        "research square",
        "research square research square",
        "medrxiv",
        "biorxiv",
    }
    COMMON_ENGLISH_TOKENS = COMMON_ENGLISH_TOKENS
    COMMON_FRENCH_TOKENS = COMMON_FRENCH_TOKENS

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.root = _TrieNode()
        self.journal_to_ids: Dict[str, List[str]] = {}
        self.journal_display_names: Dict[str, str] = {}
        self.journal_variants: Dict[str, Set[str]] = {}
        self.journal_token_len: Dict[str, int] = {}
        self.one_word_journals: Set[str] = set()
        self.nan_journal_ids: List[str] = []
        self.normalized_alias_to_canonical: Dict[str, str] = {}
        self.pipeline_phrase_tokens = [self._tokenize(p) for p in self.PIPELINE_PHRASES]
        self.last_detected_journals: List[str] = []
        self.last_detected_journal_names: List[str] = []
        self.query_debug: Dict[str, Dict[str, Any]] = {}
        self.processed_queries = 0
        self.candidate_reranker = ComponentCandidateReranker(
            config,
            config.get("components", {}).get("journal_detector_fr", {}),
            "journal_detector_fr",
        )
        self._build_normalized_alias_lookup()

    def _build_normalized_alias_lookup(self) -> None:
        self.normalized_alias_to_canonical = {}
        for canonical_key, aliases in self.CANONICAL_JOURNAL_ALIASES.items():
            normalized_canonical = " ".join(self._normalize_journal_tokens(canonical_key.split()))
            self.normalized_alias_to_canonical[normalized_canonical] = canonical_key
            for alias in aliases:
                normalized_alias = " ".join(self._normalize_journal_tokens(alias.split()))
                if normalized_alias:
                    self.normalized_alias_to_canonical[normalized_alias] = canonical_key

    def _normalize_text(self, text: str) -> str:
        norm = unicodedata.normalize("NFKC", str(text).lower())
        norm = norm.translate(self.FRENCH_CHAR_REPLACEMENTS)
        norm = self.MULTISPACE_PATTERN.sub(" ", norm).strip()
        return norm

    def _strip_social_handles(self, text: str) -> str:
        return self.MULTISPACE_PATTERN.sub(" ", self.HANDLE_PATTERN.sub(" ", text)).strip()

    def _tokenize(self, text: str) -> List[str]:
        return self.TOKEN_PATTERN.findall(self._normalize_text(text))

    def _normalize_journal_tokens(self, tokens: List[str]) -> List[str]:
        out = []
        for tok in tokens:
            canonical_tok = unicodedata.normalize("NFKC", str(tok).casefold())
            canonical_tok = canonical_tok.translate(self.FRENCH_CHAR_REPLACEMENTS)
            mapped = self.JOURNAL_TOKEN_EQUIVS.get(canonical_tok, canonical_tok)
            if mapped in self.JOURNAL_TOKEN_DROP:
                continue
            out.append(mapped)
        return out

    def _journal_key_from_text(self, text: str) -> str:
        return self._canonicalize_journal_key(" ".join(self._normalize_journal_tokens(self._tokenize(text))))

    def _canonicalize_journal_key(self, journal_key: str) -> str:
        key = " ".join(self._normalize_journal_tokens(journal_key.split()))
        return self.normalized_alias_to_canonical.get(key, key)

    def _display_name_for_key(self, canonical_key: str) -> str:
        variants = sorted(self.journal_variants.get(canonical_key, set()))
        if not variants:
            return canonical_key
        if len(variants) == 1:
            return variants[0]
        return " | ".join(variants)

    def _alias_token_lists_for_key(self, canonical_key: str) -> List[List[str]]:
        aliases = self.CANONICAL_JOURNAL_ALIASES.get(canonical_key, set())
        token_lists: List[List[str]] = []
        seen: Set[str] = set()
        for alias in aliases:
            tokens = self._normalize_journal_tokens(alias.split())
            alias_key = " ".join(tokens)
            if not tokens or alias_key in seen:
                continue
            seen.add(alias_key)
            token_lists.append(tokens)
        return token_lists

    def _insert(self, tokens: List[str], journal_key: str):
        node = self.root
        for tok in tokens:
            nxt = node.children.get(tok)
            if nxt is None:
                nxt = _TrieNode()
                node.children[tok] = nxt
            node = nxt
        node.journals.append(journal_key)

    def _is_preprint_server_journal(self, journal: str) -> bool:
        normalized_tokens = self._normalize_journal_tokens(self._tokenize(journal))
        if not normalized_tokens:
            return False
        normalized_key = " ".join(normalized_tokens)
        if normalized_key in self.PREPRINT_SERVER_JOURNAL_KEYS:
            return True
        return "ssrn" in normalized_tokens

    def set_collection(self, collection: Any):
        self.root = _TrieNode()
        self.journal_to_ids = {}
        self.journal_display_names = {}
        self.journal_variants = {}
        self.journal_token_len = {}
        self.one_word_journals = set()
        self.nan_journal_ids = []
        self.query_debug = {}
        self.processed_queries = 0
        for paper in collection:
            pid = str(paper.get("cord_uid", "")).strip()
            journal = str(paper.get("journal", "")).strip()
            if not journal or journal.lower() in {"nan", "none"}:
                journal = str(paper.get("venue", "")).strip()
            if not pid:
                continue
            if (
                not journal
                or journal.strip().lower() == 'nan'
                or self._is_preprint_server_journal(journal)
            ):
                self.nan_journal_ids.append(pid)
                continue
            raw_tokens = self._normalize_journal_tokens(self._tokenize(journal))
            if not raw_tokens:
                continue
            raw_key = " ".join(raw_tokens)
            key = self._canonicalize_journal_key(raw_key)
            canonical_tokens = key.split()
            if key not in self.journal_to_ids:
                self.journal_to_ids[key] = [pid]
                self.journal_variants[key] = {journal}
                self.journal_display_names[key] = journal
                self.journal_token_len[key] = len(canonical_tokens)
                self._insert(canonical_tokens, key)
                for alias_tokens in self._alias_token_lists_for_key(key):
                    if alias_tokens != canonical_tokens:
                        self._insert(alias_tokens, key)
                if raw_tokens != canonical_tokens:
                    self._insert(raw_tokens, key)
                if len(canonical_tokens) == 1:
                    self.one_word_journals.add(canonical_tokens[0])
            else:
                self.journal_to_ids[key].append(pid)
                self.journal_variants.setdefault(key, set()).add(journal)
                self.journal_display_names[key] = self._display_name_for_key(key)
                if raw_tokens != canonical_tokens:
                    self._insert(raw_tokens, key)
                continue
            self.journal_display_names[key] = self._display_name_for_key(key)

        self.candidate_reranker.set_collection(collection)

    def _canonicalize_overlap_key(self, journal_key: str) -> str:
        return self._canonicalize_journal_key(journal_key)

    def _find_matches(self, query_tokens: List[str]) -> Set[str]:
        out: Set[str] = set()
        n = len(query_tokens)
        i = 0
        while i < n:
            node = self.root
            matches_by_span = []
            j = i
            while j < n:
                node = node.children.get(query_tokens[j])
                if node is None:
                    break
                if node.journals:
                    current_len = j - i + 1
                    for journal in node.journals:
                        matches_by_span.append((current_len, journal))
                j += 1
            if matches_by_span:
                matches_by_span.sort(key=lambda item: (-item[0], item[1]))
                kept = []
                for span_len, journal in matches_by_span:
                    canonical = self._canonicalize_overlap_key(journal)
                    subsumed = False
                    for kept_len, kept_journal in kept:
                        kept_canonical = self._canonicalize_overlap_key(kept_journal)
                        if canonical == kept_canonical:
                            kept.append((span_len, journal))
                            subsumed = True
                            break
                        kept_tokens = kept_canonical.split()
                        journal_tokens = canonical.split()
                        if len(kept_tokens) > len(journal_tokens):
                            for start in range(0, len(kept_tokens) - len(journal_tokens) + 1):
                                if kept_tokens[start:start + len(journal_tokens)] == journal_tokens:
                                    subsumed = True
                                    break
                        if subsumed:
                            break
                    if not subsumed:
                        kept.append((span_len, journal))
                chosen = [journal for _, journal in kept]
                out.update(chosen)
                i += max(span_len for span_len, _ in matches_by_span)
            else:
                i += 1
        return out

    def _find_exact_alias_matches(self, query_tokens: List[str]) -> Set[str]:
        out: Set[str] = set()
        seen_aliases: Set[str] = set()
        for normalized_alias, canonical_key in self.normalized_alias_to_canonical.items():
            if normalized_alias in seen_aliases:
                continue
            seen_aliases.add(normalized_alias)
            if canonical_key not in self.journal_to_ids:
                continue
            if self._has_exact_phrase_match(query_tokens, normalized_alias):
                out.add(canonical_key)
        return out

    def _journal_matches_social_handle(self, journal_key: str, handle: str) -> bool:
        normalized_handle = unicodedata.normalize("NFKC", str(handle).casefold()).strip()
        if not normalized_handle:
            return False
        candidate_keys: Set[str] = {self._canonicalize_overlap_key(journal_key)}
        for alias_tokens in self._alias_token_lists_for_key(journal_key):
            raw_alias_key = " ".join(alias_tokens)
            if raw_alias_key:
                candidate_keys.add(raw_alias_key)
            alias_key = self._canonicalize_overlap_key(raw_alias_key)
            if alias_key:
                candidate_keys.add(alias_key)
        compact_handle = normalized_handle.replace("_", "")
        for candidate_key in candidate_keys:
            candidate_compact = candidate_key.replace(" ", "")
            candidate_with_underscores = candidate_key.replace(" ", "_")
            if normalized_handle in {candidate_key, candidate_with_underscores}:
                return True
            if compact_handle == candidate_compact:
                return True
            if normalized_handle.startswith(f"{candidate_with_underscores}_"):
                return True
            if compact_handle.startswith(candidate_compact) and "_" in normalized_handle:
                return True
        return False

    def _find_handle_matches(self, query_norm: str) -> Set[str]:
        out: Set[str] = set()
        handles = {
            match.group(0).lstrip("@")
            for match in self.HANDLE_PATTERN.finditer(query_norm)
        }
        if not handles:
            return out
        for journal_key in self.journal_to_ids.keys():
            if any(self._journal_matches_social_handle(journal_key, handle) for handle in handles):
                out.add(journal_key)
        return out

    def _is_blocked_journal(self, journal_key: str) -> bool:
        if journal_key in self.BLOCKED_JOURNAL_WORDS:
            return True
        if journal_key in self.COMMON_WORDS:
            return True
        return False

    def _is_singleton_journal(self, journal_key: str) -> bool:
        return len(self.journal_to_ids.get(journal_key, [])) <= 1

    def _pipeline_next_word_matches(self, query_tokens: List[str]) -> Set[str]:
        out: Set[str] = set()
        n = len(query_tokens)
        for phrase_toks in self.pipeline_phrase_tokens:
            m = len(phrase_toks)
            if m == 0 or n <= m:
                continue
            for i in range(0, n - m):
                if query_tokens[i:i + m] == phrase_toks:
                    if i + m < n:
                        next_tok = query_tokens[i + m]
                        if next_tok in self.NEXT_TOKEN_STOP:
                            continue
                        if next_tok in self.one_word_journals:
                            out.add(next_tok)
        return out

    def _is_common_english_one_word_journal(self, journal_key: str) -> bool:
        toks = journal_key.split()
        return len(toks) == 1 and toks[0] in self.COMMON_ENGLISH_TOKENS

    def _is_common_french_one_word_journal(self, journal_key: str) -> bool:
        toks = journal_key.split()
        return len(toks) == 1 and toks[0] in self.COMMON_FRENCH_TOKENS

    def _is_ambiguous_one_word_journal(self, journal_key: str) -> bool:
        toks = journal_key.split()
        return len(toks) == 1 and toks[0] in self.AMBIGUOUS_ONE_WORD_JOURNALS

    def _is_risky_one_word_journal(self, journal_key: str) -> bool:
        return (
            self._is_common_english_one_word_journal(journal_key)
            or self._is_common_french_one_word_journal(journal_key)
            or self._is_ambiguous_one_word_journal(journal_key)
        )

    def _has_pipeline_phrase(self, query_norm: str, journal_key: str) -> bool:
        for lead in self.PIPELINE_PHRASES:
            if f"{lead} {journal_key}" in query_norm:
                return True
        return False

    def _has_citation_marker(self, query_norm: str) -> bool:
        return any(marker in query_norm for marker in self.CITATION_MARKERS)

    def _has_token_scoped_citation_marker_near_journal(self, query_tokens: List[str], journal_key: str) -> bool:
        journal_tokens = journal_key.split()
        if len(journal_tokens) != 1:
            return False
        journal_token = journal_tokens[0]
        for idx, tok in enumerate(query_tokens):
            if tok != journal_token:
                continue
            left = max(0, idx - self.RISKY_JOURNAL_CITATION_WINDOW)
            window_tokens = query_tokens[left:idx]
            if any(window_tok in self.TOKEN_SCOPED_CITATION_MARKERS for window_tok in window_tokens):
                return True
        return False

    def _has_delimited_journal_reference(self, query_norm: str, journal_key: str) -> bool:
        escaped = re.escape(journal_key)
        patterns = (
            rf"[-|]\s*{escaped}(?:\s|$)",
            rf"{escaped}\s*[-|]\s*(?:pubmed|pmid|doi|nih|pmc|medrxiv|biorxiv)\b",
            rf"{escaped}\s*\((?:pubmed|pmid|doi|nih|pmc)\b",
        )
        return any(re.search(pattern, query_norm) for pattern in patterns)

    def _has_pipe_delimited_journal_reference(self, query_norm: str, journal_key: str) -> bool:
        escaped = re.escape(journal_key)
        if self._is_risky_one_word_journal(journal_key):
            patterns = (
                rf"\|\s*{escaped}(?:\s*\||\s*$)",
            )
        else:
            patterns = (
                rf"\|\s*{escaped}(?:\s|$)",
            )
        return any(re.search(pattern, query_norm) for pattern in patterns)

    def _frontiers_field_matches(self, query_norm: str, query_tokens: List[str]) -> Set[str]:
        if "frontiers" not in query_tokens:
            return set()
        def maybe_add_frontiers_candidate(token: str, out: Set[str]) -> None:
            if token in {"frontiers", "in", "title"}:
                return
            candidate = f"frontiers {token}"
            if candidate not in self.journal_to_ids:
                return
            if self._is_risky_one_word_journal(token) and not self._has_strong_journal_cue(
                query_norm,
                token,
                query_tokens,
            ):
                return
            out.add(candidate)

        out: Set[str] = set()
        pipe_parts = [part.strip() for part in query_norm.split("|")]
        if len(pipe_parts) >= 2:
            trailing_tokens = self._normalize_journal_tokens(self._tokenize(pipe_parts[-1]))
            if trailing_tokens:
                for tok in trailing_tokens:
                    maybe_add_frontiers_candidate(tok, out)
        for tok in query_tokens:
            maybe_add_frontiers_candidate(tok, out)
        return out

    def _should_suppress_preprint_journal(self, query_norm: str, journal_key: str) -> bool:
        if journal_key not in self.PREPRINT_SERVER_JOURNAL_KEYS:
            return False
        if any(term in query_norm for term in self.PREPRINT_TERMS):
            return True
        if not any(term in query_norm for term in self.PREPRINT_POSTED_TERMS):
            return False
        if not any(term in query_norm for term in self.PREPRINT_PUBLISHED_TERMS):
            return False
        posted_pattern = "|".join(re.escape(term) for term in sorted(self.PREPRINT_POSTED_TERMS))
        preposition_pattern = "|".join(re.escape(term) for term in sorted(self.PREPRINT_PREPOSITIONS))
        return re.search(
            rf"(?:{posted_pattern})(?:\s+\w+){{0,4}}\s+(?:{preposition_pattern})\s+{re.escape(journal_key)}\b",
            query_norm,
        ) is not None

    def _has_explicit_journal_label(self, query_norm: str, journal_key: str) -> bool:
        for prefix in self.EXPLICIT_JOURNAL_LABEL_PREFIXES:
            if f"{prefix} {journal_key}" in query_norm:
                return True
        for prefix in self.EXPLICIT_JOURNAL_PREPOSITIONAL_PREFIXES:
            if f"{prefix} {journal_key}" in query_norm:
                return True
        return False

    def _has_explicit_journal_phrase(self, query_norm: str, journal_key: str) -> bool:
        if self._has_pipeline_phrase(query_norm, journal_key):
            return True
        return self._has_explicit_journal_label(query_norm, journal_key)

    def _has_strong_journal_cue(self, query_norm: str, journal_key: str, query_tokens: Optional[List[str]] = None) -> bool:
        if self._is_risky_one_word_journal(journal_key):
            if self._has_explicit_journal_phrase(query_norm, journal_key):
                return True
            if self._has_pipe_delimited_journal_reference(query_norm, journal_key):
                return True
            if query_tokens and self._has_token_scoped_citation_marker_near_journal(query_tokens, journal_key):
                return True
            return False
        if self._has_pipeline_phrase(query_norm, journal_key):
            return True
        if self._has_explicit_journal_label(query_norm, journal_key):
            return True
        return self._has_delimited_journal_reference(query_norm, journal_key)

    def _has_exact_phrase_match(self, query_tokens: List[str], journal_key: str) -> bool:
        journal_tokens = journal_key.split()
        if not journal_tokens:
            return False
        m = len(journal_tokens)
        for i in range(0, len(query_tokens) - m + 1):
            if query_tokens[i:i + m] == journal_tokens:
                return True
        return False

    def _is_than_context_match(self, query_tokens: List[str], journal_key: str) -> bool:
        journal_tokens = journal_key.split()
        if not journal_tokens:
            return False
        m = len(journal_tokens)
        for i in range(0, len(query_tokens) - m + 1):
            if query_tokens[i:i + m] != journal_tokens:
                continue
            if i >= 1 and query_tokens[i - 1] in self.COMPARATIVE_PRECEDING_TOKENS:
                return True
            if (
                i >= 2
                and query_tokens[i - 2] in self.COMPARATIVE_PRECEDING_TOKENS
                and query_tokens[i - 1] in {"the", "le", "la", "les"}
            ):
                return True
        return False

    def _is_context_noun_match(self, query_tokens: List[str], journal_key: str) -> bool:
        journal_tokens = journal_key.split()
        if not journal_tokens:
            return False
        m = len(journal_tokens)
        for i in range(0, len(query_tokens) - m + 1):
            if query_tokens[i:i + m] != journal_tokens:
                continue
            if i + m < len(query_tokens) and query_tokens[i + m] in self.JOURNAL_CONTEXT_NOUNS:
                return True
            if i > 0 and query_tokens[i - 1] in self.CONTEXT_PRECEDING_TOKENS:
                return True
        return False

    def _matched_surface_forms(self, journal_key: str, query_tokens: List[str]) -> Set[str]:
        candidates: Set[str] = {journal_key}
        for alias_tokens in self._alias_token_lists_for_key(journal_key):
            alias_key = " ".join(alias_tokens)
            if alias_key:
                candidates.add(alias_key)
        for variant in self.journal_variants.get(journal_key, set()):
            variant_key = " ".join(self._normalize_journal_tokens(self._tokenize(variant)))
            if variant_key:
                candidates.add(variant_key)
        return {surface for surface in candidates if self._has_exact_phrase_match(query_tokens, surface)}

    def _has_multiple_explicit_journal_mentions(
        self,
        candidate_journals: Set[str],
        query_tokens: List[str],
        handle_matches: Optional[Set[str]] = None,
    ) -> bool:
        explicit_families: Set[str] = set()
        for journal_key in candidate_journals:
            if not self._matched_surface_forms(journal_key, query_tokens):
                continue
            explicit_families.add(self._family_key_for_journal(journal_key))
            if len(explicit_families) > 1:
                return True
        for journal_key in handle_matches or set():
            explicit_families.add(self._family_key_for_journal(journal_key))
            if len(explicit_families) > 1:
                return True
        return False

    def _surface_precision(self, surface_form: str) -> str:
        if self._is_risky_one_word_journal(surface_form):
            return "low"
        if surface_form in self.RISKY_TWO_WORD_JOURNALS:
            return "low"
        surface_tokens = surface_form.split()
        if (
            1 < len(surface_tokens) <= 2
            and all(tok in self.GENERIC_DISCIPLINE_TOKENS for tok in surface_tokens)
        ):
            return "low"
        if len(surface_tokens) == 2 and any(tok in self.GENERIC_DISCIPLINE_TOKENS for tok in surface_tokens):
            return "medium"
        return "high"

    def _matched_low_precision_surface_requires_strong_cue(
        self,
        journal_key: str,
        query_norm: str,
        query_tokens: List[str],
    ) -> bool:
        matched_surfaces = self._matched_surface_forms(journal_key, query_tokens)
        if not matched_surfaces:
            return False
        surface_precisions = {surface: self._surface_precision(surface) for surface in matched_surfaces}
        if any(precision == "high" for precision in surface_precisions.values()):
            return False
        return any(
            precision == "low" and not self._has_strong_journal_cue(query_norm, surface, query_tokens)
            for surface, precision in surface_precisions.items()
        )

    def _is_generic_two_token_journal(self, journal_key: str) -> bool:
        toks = journal_key.split()
        if len(toks) != 2:
            return False
        return all(
            tok in self.COMMON_WORDS
            or tok in self.COMMON_ENGLISH_TOKENS
            or tok in self.COMMON_FRENCH_TOKENS
            for tok in toks
        )

    def _has_punctuation_bridged_two_token_match(self, query_norm: str, journal_key: str) -> bool:
        toks = journal_key.split()
        if len(toks) != 2:
            return False
        left, right = map(re.escape, toks)
        return re.search(rf"\b{left}\b\s*[,;:]\s*\b{right}\b", query_norm) is not None

    def _expand_family_matches(self, accepted: Set[str]) -> Set[str]:
        expanded = set(accepted)
        for journal_key in list(accepted):
            family_key = self._canonicalize_overlap_key(journal_key)
            family_prefixes = self.FAMILY_EXPANSIONS.get(family_key, [])
            if not family_prefixes:
                continue
            for known_journal in self.journal_to_ids.keys():
                for prefix in family_prefixes:
                    if self._matches_family_prefix(known_journal, prefix):
                        expanded.add(known_journal)
                        break
        return expanded

    def _matches_family_prefix(self, journal_key: str, prefix: str) -> bool:
        normalized_prefix = self._canonicalize_overlap_key(prefix)
        candidate_keys: Set[str] = {self._canonicalize_overlap_key(journal_key)}

        for alias_tokens in self._alias_token_lists_for_key(journal_key):
            alias_key = self._canonicalize_overlap_key(" ".join(alias_tokens))
            if alias_key:
                candidate_keys.add(alias_key)

        for variant in self.journal_variants.get(journal_key, set()):
            variant_key = self._canonicalize_overlap_key(
                " ".join(self._normalize_journal_tokens(self._tokenize(variant)))
            )
            if variant_key:
                candidate_keys.add(variant_key)

        return any(
            candidate_key == normalized_prefix or candidate_key.startswith(f"{normalized_prefix} ")
            for candidate_key in candidate_keys
        )

    def _family_key_for_journal(self, journal_key: str) -> str:
        canonical_key = self._canonicalize_overlap_key(journal_key)
        for family_key, family_prefixes in self.FAMILY_EXPANSIONS.items():
            prefixes = [family_key, *family_prefixes]
            if any(self._matches_family_prefix(canonical_key, prefix) for prefix in prefixes):
                return family_key
        return canonical_key

    def _title_key(self, title: str) -> str:
        return " ".join(self._tokenize(title))

    def _journal_surface_preference(self, journal: str) -> tuple:
        journal_text = str(journal or "").strip()
        alnum_only = re.sub(r"[^a-z0-9]+", "", journal_text.lower())
        punctuation_count = sum(1 for ch in journal_text if not ch.isalnum() and not ch.isspace())
        return (punctuation_count, len(journal_text), alnum_only, journal_text.lower())

    def _dedupe_equivalent_candidates(self, candidate_ids: List[str], collection: Any) -> List[str]:
        if not collection:
            return candidate_ids
        paper_lookup: Dict[str, Dict[str, Any]] = {}
        for paper in collection:
            pid = str(paper.get("cord_uid", "")).strip()
            if pid:
                paper_lookup[pid] = paper
        grouped: Dict[tuple, str] = {}
        ordered_reps: List[str] = []
        for pid in candidate_ids:
            paper = paper_lookup.get(pid)
            if not paper:
                ordered_reps.append(pid)
                continue
            title_key = self._title_key(str(paper.get("title", "") or ""))
            journal_key = self._journal_key_from_text(str(paper.get("journal", "") or ""))
            if not title_key or not journal_key:
                ordered_reps.append(pid)
                continue
            signature = (title_key, journal_key)
            current_rep = grouped.get(signature)
            if current_rep is None:
                grouped[signature] = pid
                ordered_reps.append(pid)
                continue
            current_paper = paper_lookup.get(current_rep, {})
            current_pref = self._journal_surface_preference(str(current_paper.get("journal", "") or ""))
            new_pref = self._journal_surface_preference(str(paper.get("journal", "") or ""))
            if new_pref < current_pref or (new_pref == current_pref and pid < current_rep):
                grouped[signature] = pid
                rep_idx = ordered_reps.index(current_rep)
                ordered_reps[rep_idx] = pid
        return ordered_reps

    def _rank_candidates(
        self,
        query_tokens: List[str],
        candidate_ids: List[str],
        matched_journals: Optional[Set[str]] = None,
        collection: Optional[Any] = None,
    ) -> List[str]:
        matched_journals = matched_journals or set()
        paper_lookup = {}
        if collection is not None:
            for paper in collection:
                pid = str(paper.get("cord_uid", "")).strip()
                if pid:
                    paper_lookup[pid] = paper
        query_token_set = set(query_tokens)
        scored = []
        for pid in candidate_ids:
            paper = paper_lookup.get(pid, {})
            title = str(paper.get("title", "") or "")
            abstract = str(paper.get("abstract", "") or "")
            journal = self._journal_key_from_text(str(paper.get("journal", "") or ""))
            doc_tokens = set(self._tokenize(f"{title} {abstract}"))
            overlap_score = len(query_token_set.intersection(doc_tokens))
            journal_coverage = 1 if journal in matched_journals else 0
            scored.append((pid, journal_coverage, overlap_score))
        scored.sort(key=lambda item: item[0])
        scored.sort(key=lambda item: item[2], reverse=True)
        scored.sort(key=lambda item: item[1], reverse=True)
        return [pid for pid, _, _ in scored]

    def process(self, query: str, collection: Any, dataset: str = "test") -> Optional[List[str]]:
        self.processed_queries += 1
        self.last_detected_journals = []
        self.last_detected_journal_names = []
        if not self.journal_to_ids:
            return None
        query_norm = self._normalize_text(query)
        detection_query_norm = self._strip_social_handles(query_norm)
        raw_query_tokens = self.TOKEN_PATTERN.findall(detection_query_norm)
        query_tokens = self._normalize_journal_tokens(raw_query_tokens)
        if not query_tokens:
            return None

        raw_matches = self._find_matches(query_tokens)
        raw_matches.update(self._find_exact_alias_matches(query_tokens))
        handle_matches = self._find_handle_matches(query_norm)
        expanded_matches: Set[str] = set(raw_matches)
        for journal_key in list(raw_matches):
            tokens = journal_key.split()
            if tokens and tokens[0] == 'the':
                stripped = ' '.join(tokens[1:])
                if stripped in self.journal_to_ids:
                    expanded_matches.add(stripped)

        if self._has_multiple_explicit_journal_mentions(expanded_matches, query_tokens, handle_matches):
            return None

        accepted: Set[str] = set()
        for journal_key in expanded_matches:
            if self._should_suppress_preprint_journal(detection_query_norm, journal_key):
                continue
            if self._is_than_context_match(query_tokens, journal_key):
                continue
            if self._is_context_noun_match(query_tokens, journal_key):
                continue
            if self._matched_low_precision_surface_requires_strong_cue(journal_key, detection_query_norm, query_tokens):
                continue
            if (
                self._is_risky_one_word_journal(journal_key)
                and not self._has_strong_journal_cue(detection_query_norm, journal_key, query_tokens)
            ):
                continue
            if self._is_blocked_journal(journal_key):
                if self._has_strong_journal_cue(detection_query_norm, journal_key, query_tokens):
                    accepted.add(journal_key)
                continue
            tokens = journal_key.split()
            if len(tokens) > 1 and any(tok in self.COMMON_WORDS for tok in tokens):
                if self._is_generic_two_token_journal(journal_key):
                    if not self._has_strong_journal_cue(detection_query_norm, journal_key, query_tokens):
                        continue
                    accepted.add(journal_key)
                    continue
                if (
                    self._has_punctuation_bridged_two_token_match(detection_query_norm, journal_key)
                    and not self._has_strong_journal_cue(detection_query_norm, journal_key, query_tokens)
                ):
                    continue
                if self._has_exact_phrase_match(query_tokens, journal_key) or self._has_strong_journal_cue(detection_query_norm, journal_key, query_tokens):
                    accepted.add(journal_key)
                continue
            accepted.add(journal_key)

        if not accepted:
            pipeline_matches = self._pipeline_next_word_matches(query_tokens)
            for journal_key in pipeline_matches:
                if journal_key in self.journal_to_ids:
                    accepted.add(journal_key)

        accepted.update(self._frontiers_field_matches(detection_query_norm, query_tokens))

        strict_accepted: Set[str] = set()
        for journal_key in accepted:
            if self._is_singleton_journal(journal_key):
                continue
            if self._is_risky_one_word_journal(journal_key):
                if self._has_strong_journal_cue(detection_query_norm, journal_key, query_tokens):
                    strict_accepted.add(journal_key)
                continue
            if self._is_blocked_journal(journal_key):
                if self._has_strong_journal_cue(detection_query_norm, journal_key, query_tokens):
                    strict_accepted.add(journal_key)
            else:
                strict_accepted.add(journal_key)

        family_keys = {self._family_key_for_journal(journal_key) for journal_key in strict_accepted}
        if len(family_keys) > 1:
            return None

        accepted = self._expand_family_matches(strict_accepted)
        if not accepted:
            return None

        query_token_set = set(query_tokens)
        def journal_priority(journal_key: str):
            journal_tokens = set(journal_key.split())
            specific_tokens = journal_tokens - self.FAMILY_GENERIC_TOKENS
            specific_overlap = len(specific_tokens.intersection(query_token_set))
            full_overlap = len(journal_tokens.intersection(query_token_set))
            return (-specific_overlap, -full_overlap, -self.journal_token_len.get(journal_key, 0), journal_key)

        ranked_journals = sorted(list(accepted), key=journal_priority)
        self.last_detected_journals = ranked_journals
        detected_journal_names = [self.journal_display_names.get(journal_key, journal_key) for journal_key in ranked_journals]
        self.last_detected_journal_names = detected_journal_names
        active_query_id = str(getattr(self, "_active_query_id", "") or "")
        if active_query_id:
            self.query_debug[active_query_id] = {
                "detected_journals": list(ranked_journals),
                "detected_journal_names": list(detected_journal_names),
            }
        candidates: List[str] = []
        seen_ids = set()
        for journal_key in ranked_journals:
            for pid in self.journal_to_ids.get(journal_key, []):
                if pid not in seen_ids:
                    seen_ids.add(pid)
                    candidates.append(pid)
        for pid in self.nan_journal_ids:
            if pid not in seen_ids:
                seen_ids.add(pid)
                candidates.append(pid)
        if not candidates:
            return None
        if active_query_id:
            self.query_debug.setdefault(active_query_id, {})
            self.query_debug[active_query_id]["candidate_ids"] = list(candidates)
        candidates = self._dedupe_equivalent_candidates(candidates, collection)
        ranked = self.candidate_reranker.rerank(query, candidates, collection, dataset=dataset)
        return ranked

    def process_without_threshold(self, query: str, collection: Any, dataset: str = "test") -> Optional[List[str]]:
        return self.process(query, collection, dataset=dataset)

    def calculate_similarity(self, query: str, collection: Any, target_paper_id: str, dataset: str = "test") -> float:
        return 1.0

