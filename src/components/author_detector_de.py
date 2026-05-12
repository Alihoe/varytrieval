from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

from src.utils.candidate_reranker import ComponentCandidateReranker

from .author_detector_en import AuthorDetectorEn


GERMAN_STOP_WORDS = {
    "aber", "als", "am", "an", "auch", "auf", "aus", "bei", "bin", "bis", "bist", "da", "dadurch",
    "daher", "darum", "das", "dass", "dein", "deine", "dem", "den", "der", "des", "dessen", "deshalb",
    "die", "dies", "dieser", "dieses", "doch", "dort", "du", "durch", "ein", "eine", "einem", "einen",
    "einer", "eines", "er", "es", "euer", "eure", "fuer", "fur", "hatte", "hatten", "hattest", "hattet",
    "hier", "hinter", "ich", "ihr", "ihre", "im", "in", "ist", "ja", "jede", "jedem", "jeden", "jeder",
    "jedes", "jener", "jenes", "jetzt", "kann", "kannst", "koennen", "koennt", "machen", "mein", "meine",
    "mit", "muss", "musst", "muessen", "muesst", "nach", "nachdem", "nein", "nicht", "nun", "oder", "seid",
    "sein", "seine", "sich", "sie", "sind", "soll", "sollen", "sollst", "sollt", "sonst", "soweit",
    "sowie", "und", "unser", "unsere", "unter", "vom", "von", "vor", "wann", "warum", "was", "weiter",
    "wenn", "wer", "werde", "werden", "werdet", "weshalb", "wie", "wieder", "wieso", "wir", "wird",
    "wirst", "wo", "woher", "wohin", "zu", "zum", "zur", "zwischen", "ueber",
}

class AuthorDetectorDe(AuthorDetectorEn):
    STOP_WORDS = AuthorDetectorEn.STOP_WORDS.union(GERMAN_STOP_WORDS)
    BLOCKED_SURNAMES = AuthorDetectorEn.BLOCKED_SURNAMES.union(
        {
            "drosten",
            "gesundheit",
            "hochschule",
            "impfung",
            "impfungen",
            "institut",
            "klinik",
            "medizin",
            "medizinische",
            "pandemie",
            "universitat",
            "virologie",
            "wissenschaft",
        }
    )
    NON_NAME_COMMON_WORDS = AuthorDetectorEn.NON_NAME_COMMON_WORDS.union(
        {
            "bericht",
            "daten",
            "ergebnisse",
            "forschung",
            "gesundheit",
            "hochschule",
            "institut",
            "klinik",
            "medizin",
            "studie",
            "universitat",
            "virologie",
            "wissenschaft",
        }
    )
    CUSTOM_STOP_WORDS = AuthorDetectorEn.CUSTOM_STOP_WORDS.union(
        {
            "biomedizinische forschung",
            "biomedizinische wissenschaften",
            "datenwissenschaft",
            "forschungsinstitut",
            "gesundheitswissenschaften",
            "klinische forschung",
            "medizinische fakultat",
            "medizinische forschung",
            "medizinische wissenschaften",
            "offentliche gesundheit",
            "offentlichen gesundheit",
            "offentliche gesundheitswesen",
            "universitatsklinikum",
            "universitatsmedizin",
        }
    )
    AFFILIATION_BLACKLIST = AuthorDetectorEn.AFFILIATION_BLACKLIST.union(
        {"charite", "klinikum", "universitatsmedizin"}
    )
    CUE_PHRASES = (
        "von",
        "laut",
        "nach",
        "autor",
        "autorin",
        "autoren",
        "autorinnen",
        "verfasst von",
        "geschrieben von",
        "koautor",
        "koautorin",
        "koautoren",
        "mitautor",
        "mitautorin",
        "mitautoren",
        "prof",
        "professor",
        "dr ",
    )
    WEAK_CUE_PHRASES = {"von", "laut", "nach"}
    AUTHOR_WORK_FOLLOWERS = AuthorDetectorEn.AUTHOR_WORK_FOLLOWERS.union(
        {
            "arbeit",
            "artikel",
            "befunde",
            "datensatz",
            "ergebnisse",
            "forschungsarbeit",
            "manuskript",
            "metaanalyse",
            "modell",
            "papier",
            "studie",
            "ubersicht",
            "vorabdruck",
            "werk",
        }
    )
    INSTITUTION_FOLLOWERS = AuthorDetectorEn.INSTITUTION_FOLLOWERS.union(
        {
            "fakultat",
            "forschungseinrichtung",
            "hochschule",
            "klinik",
            "klinikum",
            "krankenhaus",
            "lehrstuhl",
            "praxis",
            "universitat",
            "universitatsklinikum",
        }
    )
    AUTHOR_REFERENCE_VERBS = AuthorDetectorEn.AUTHOR_REFERENCE_VERBS.union(
        {
            "argumentiert",
            "behauptet",
            "beschreibt",
            "betont",
            "erklart",
            "findet",
            "folgert",
            "hebt",
            "identifiziert",
            "meint",
            "merkt",
            "nennt",
            "notiert",
            "schatzt",
            "schreibt",
            "schrieb",
            "schlagt",
            "schlussfolgert",
            "sagt",
            "zeigt",
        }
    )
    AUTHOR_CUE_NON_NAME_TOKENS = AuthorDetectorEn.AUTHOR_CUE_NON_NAME_TOKENS.union(
        {
            "argumentieren",
            "argumentiert",
            "behaupten",
            "behauptet",
            "beschreiben",
            "beschreibt",
            "betonen",
            "betont",
            "erklaren",
            "erklart",
            "finden",
            "findet",
            "folgern",
            "folgert",
            "lassen",
            "lasst",
            "meinen",
            "meint",
            "merken",
            "merkt",
            "nennen",
            "nennt",
            "notieren",
            "notiert",
            "schatzen",
            "schatzt",
            "schlagen",
            "schlagt",
            "sagen",
            "sagt",
            "zeigen",
            "zeigt",
        }
    )
    # German cue phrases that unambiguously introduce a person's name,
    # analogous to "author"/"authors" in English.  Used in
    # _passes_cue_phrase_context to gate the AUTHOR_CUE_NON_NAME_TOKENS check.
    GERMAN_PERSON_CUE_PHRASES = frozenset({"autor", "autorin", "autoren", "autorinnen"})
    POSSESSIVE_NON_AUTHOR_FOLLOWERS = AuthorDetectorEn.POSSESSIVE_NON_AUTHOR_FOLLOWERS.union(
        {
            "bevolkerung",
            "dienst",
            "dienste",
            "gesundheit",
            "ministerium",
            "offentlich",
            "offentliche",
            "politik",
            "presse",
            "regierung",
        }
    )
    POSSESSIVE_SKIP_TOKENS = STOP_WORDS.union(
        {
            "aktuelle",
            "aktuellen",
            "erste",
            "fruhere",
            "letzte",
            "neu",
            "neue",
            "neuen",
            "originale",
            "vollstandige",
            "vorabdruck",
            "veroffentlichte",
        }
    )
    AUTHOR_LIST_JOINERS = {"and", "or", "und", "oder"}
    LOCATION_PREPOSITIONS = AuthorDetectorEn.LOCATION_PREPOSITIONS.union(
        {"bei", "im", "innerhalb", "nahe", "uber", "von"}
    )
    GREETING_TOKENS = AuthorDetectorEn.GREETING_TOKENS.union(
        {"guten", "hallo", "liebe", "lieber", "moin", "servus"}
    )
    SECOND_PERSON_TOKENS = AuthorDetectorEn.SECOND_PERSON_TOKENS.union(
        {"dein", "deine", "dir", "dich", "du", "euch", "ihr"}
    )
    DIRECT_ADDRESS_FOLLOWERS = AuthorDetectorEn.DIRECT_ADDRESS_FOLLOWERS.union(
        {"bitte", "danke"}
    )
    AUTHOR_PREFIX_SKIP_TOKENS = AuthorDetectorEn.AUTHOR_PREFIX_SKIP_TOKENS.union(
        {"bei", "mit"}
    )
    AFFILIATION_START_TOKENS = AuthorDetectorEn.AFFILIATION_START_TOKENS.union(
        {
            "fakultat",
            "forschungszentrum",
            "hochschule",
            "institut",
            "klinik",
            "klinikum",
            "krankenhaus",
            "universitat",
            "universitatsklinikum",
            "zentrum",
        }
    )
    AFFILIATION_LEAD_PREFIXES = AuthorDetectorEn.AFFILIATION_LEAD_PREFIXES + (
        "aus dem ",
        "aus der ",
        "fakultat fur ",
        "hochschule fur ",
        "institut fur ",
        "klinik fur ",
        "krankenhaus ",
        "universitat ",
        "universitatsklinikum ",
        "zentrum fur ",
    )
    COMMENTARY_ATTRIBUTION_VERBS = AuthorDetectorEn.COMMENTARY_ATTRIBUTION_VERBS.union(
        {
            "analysiert",
            "bemerkt",
            "kommentiert",
            "meint",
            "reagiert",
            "schaut",
            "schrieb",
            "sieht",
            "uberpruft",
            "untersucht",
        }
    )
    COMMENTARY_REFERENCE_TOKENS = AuthorDetectorEn.COMMENTARY_REFERENCE_TOKENS.union(
        {
            "analyse",
            "artikel",
            "arbeit",
            "befunde",
            "bericht",
            "daten",
            "ergebnisse",
            "papier",
            "studie",
            "thread",
        }
    )
    AFFILIATION_ENTITY_TOKENS = AuthorDetectorEn.AFFILIATION_ENTITY_TOKENS.union(
        {
            "fakultat",
            "forschung",
            "hochschule",
            "institut",
            "journal",
            "klinik",
            "klinikum",
            "krankenhaus",
            "universitat",
            "wissenschaft",
            "zentrum",
        }
    )
    PUBLICATION_FULL_NAME_TOKENS = AuthorDetectorEn.PUBLICATION_FULL_NAME_TOKENS.union(
        {
            "fachzeitschrift",
            "gesellschaft",
            "magazin",
            "nachrichten",
            "presse",
            "verlag",
            "zeitschrift",
        }
    )
    BIOGRAPHICAL_ROLE_TOKENS = AuthorDetectorEn.BIOGRAPHICAL_ROLE_TOKENS.union(
        {
            "berater",
            "beraterin",
            "chefarzt",
            "dekan",
            "direktor",
            "doktor",
            "forscher",
            "forscherin",
            "grunder",
            "leiter",
            "leiterin",
            "mitglied",
            "minister",
            "offizieller",
            "prasident",
            "professorin",
            "sprecher",
            "sprecherin",
            "wissenschaftler",
            "wissenschaftlerin",
        }
    )
    BIOGRAPHICAL_VERB_TOKENS = AuthorDetectorEn.BIOGRAPHICAL_VERB_TOKENS.union(
        {
            "arbeitet",
            "arbeitete",
            "arbeitend",
            "dient",
            "diente",
            "hat",
            "hatte",
            "hielt",
            "halt",
            "ist",
            "sind",
            "war",
            "waren",
        }
    )
    CLAUSAL_SUBJECT_TOKENS = AuthorDetectorEn.CLAUSAL_SUBJECT_TOKENS.union(
        {"das", "dies", "es", "welche", "welcher", "welches"}
    )
    EDITORIAL_ROLE_PREFIXES = AuthorDetectorEn.EDITORIAL_ROLE_PREFIXES + (
        "chefredakteur",
        "chefredakteurin",
        "herausgeber",
        "herausgeberin",
    )
    ADDRESS_CONNECTOR_TOKENS = AuthorDetectorEn.ADDRESS_CONNECTOR_TOKENS.union(
        {"am", "an", "bei", "im", "von", "zu", "zum", "zur"}
    )
    SOURCE_ATTRIBUTION_PATTERNS = AuthorDetectorEn.SOURCE_ATTRIBUTION_PATTERNS + (
        r"veroffentlicht\s+von",
        r"publiziert\s+von",
        r"geteilt\s+durch",
        r"uber\s+geteilt\s+von",
    )

    def _is_incomplete_titled_name_fragment(self, query: str, variant: str) -> bool:
        if not super()._is_incomplete_titled_name_fragment(query, variant):
            return False
        # The parent fires when a German discourse word (e.g. "obwohl") follows the
        # variant in the accumulator because it is not in STOP_WORDS.  If there is
        # sentence-boundary punctuation (colon, quote, bracket…) between the last
        # variant token and that continuation token in the raw text, the alleged
        # continuation belongs to a new clause, not to the name.
        variant_toks = self._tokens(variant)
        variant_pattern = r"[\s.]+".join(re.escape(t) for t in variant_toks)
        title_regex = re.compile(r"(?i)\b(dr\.?|prof\.?|professor)\b")
        q = str(query or "")
        for match in title_regex.finditer(q):
            tail = q[match.end(): match.end() + 80]
            vm = re.search(rf"(?i){variant_pattern}", tail)
            if vm and re.match(r'\s*[:\;\"\'\[\(]', tail[vm.end():]):
                return False
        return True

    def _is_hard_blocked(self, text: str) -> bool:
        if super()._is_hard_blocked(text):
            return True
        # In German context, also hard-block any multi-token variant whose surname
        # (last token) is individually soft-blocked (e.g. "c drosten" when "drosten"
        # is in BLOCKED_SURNAMES).  Single-token variants are handled by the normal
        # soft-block path in process().
        toks = text.strip().split()
        if len(toks) >= 2:
            for form in self._normalize_block_token_forms(toks[-1]):
                if form in self.BLOCKED_SURNAMES:
                    return True
        return False

    def _create_name_variants(
        self,
        first_toks: List[str],
        last_toks: List[str],
        surname_hyphenated: bool = False,
    ) -> Set[Tuple[str, str]]:
        variants = super()._create_name_variants(first_toks, last_toks, surname_hyphenated=surname_hyphenated)
        # For single first names of >=5 chars, also register a 3-char prefix as an
        # abbreviated given-name form so that e.g. "Avi Nath" in a query matches a
        # collection entry stored as "Avindra Nath".
        if first_toks and len(first_toks) == 1 and len(first_toks[0]) >= 5:
            prefix = first_toks[0][:3]
            surname = " ".join(last_toks)
            if surname:
                prefix_full = f"{prefix} {surname}"
                prefix_full_rev = f"{surname} {prefix}"
                variants = set(variants)
                if not self._is_soft_blocked(prefix_full):
                    variants.add((prefix_full, "full"))
                if not self._is_soft_blocked(prefix_full_rev):
                    variants.add((prefix_full_rev, "full"))
        return variants

    def _passes_cue_phrase_context(self, query, query_tokens, surname, cue_phrase, surname_idx):
        if cue_phrase in self.GERMAN_PERSON_CUE_PHRASES:
            if self._is_soft_blocked(surname):
                return False
            if surname in self.AUTHOR_CUE_NON_NAME_TOKENS:
                return False
        return super()._passes_cue_phrase_context(query, query_tokens, surname, cue_phrase, surname_idx)

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.candidate_reranker = ComponentCandidateReranker(
            config,
            config.get("components", {}).get("author_detector_de", {}),
            "author_detector_de",
        )
