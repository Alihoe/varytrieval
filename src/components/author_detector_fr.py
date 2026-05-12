from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

from src.utils.candidate_reranker import ComponentCandidateReranker

from .author_detector_en import AuthorDetectorEn


FRENCH_STOP_WORDS = {
    "a", "alors", "apres", "au", "aucun", "aucune", "aussi", "autre", "autres", "aux", "avait",
    "avaient", "avec", "avoir", "bon", "car", "ce", "cela", "ces", "cet", "cette", "ceux", "chaque",
    "chez", "comme", "comment", "dans", "de", "des", "depuis", "doit", "donc", "dos", "du", "elle",
    "elles", "en", "encore", "entre", "est", "etaient", "etait", "etre", "eu", "fait", "faites",
    "fois", "font", "hors", "ici", "il", "ils", "je", "juste", "la", "le", "les", "leur", "leurs",
    "lui", "ma", "mais", "mes", "moi", "mon", "meme", "ni", "nos", "notre", "nous", "on", "ont", "ou",
    "par", "parce", "pas", "peut", "peu", "plupart", "pour", "pourquoi", "quand", "que", "quel",
    "quelle", "quelles", "quels", "qui", "sa", "sans", "se", "sera", "seront", "ses", "si", "sien",
    "son", "sont", "sous", "sur", "ta", "te", "tes", "toi", "ton", "tous", "tout", "trop", "tu", "un",
    "une", "vos", "votre", "vous", "y",
}


class AuthorDetectorFr(AuthorDetectorEn):
    STOP_WORDS = AuthorDetectorEn.STOP_WORDS.union(FRENCH_STOP_WORDS)
    BLOCKED_SURNAMES = AuthorDetectorEn.BLOCKED_SURNAMES.union(
        {
            "clinique",
            "hopital",
            "institut",
            "medecine",
            "medicale",
            "pandemie",
            "recherche",
            "sante",
            "science",
            "scientifique",
            "universite",
            "vaccination",
            "vaccinations",
            "virologie",
        }
    )
    NON_NAME_COMMON_WORDS = AuthorDetectorEn.NON_NAME_COMMON_WORDS.union(
        {
            "article",
            "clinique",
            "donnees",
            "etude",
            "hopital",
            "institut",
            "medecine",
            "recherche",
            "resultats",
            "sante",
            "science",
            "universite",
            "virologie",
        }
    )
    CUSTOM_STOP_WORDS = AuthorDetectorEn.CUSTOM_STOP_WORDS.union(
        {
            "centre hospitalier universitaire",
            "faculte de medecine",
            "hopital universitaire",
            "institut de recherche",
            "recherche biomedicale",
            "recherche clinique",
            "recherche medicale",
            "sante publique",
            "science des donnees",
            "sciences biomedicales",
            "sciences de la sante",
            "sciences medicales",
            "systeme de sante publique",
        }
    )
    AFFILIATION_BLACKLIST = AuthorDetectorEn.AFFILIATION_BLACKLIST.union(
        {"chu", "hopital", "universite"}
    )
    CUE_PHRASES = (
        "de",
        "selon",
        "d'apres",
        "d apres",
        "auteur",
        "auteure",
        "auteurs",
        "autrices",
        "ecrit par",
        "ecrite par",
        "ecrits par",
        "ecrites par",
        "redige par",
        "redigee par",
        "rediges par",
        "redigees par",
        "coauteur",
        "coautrice",
        "coauteurs",
        "cosigne par",
        "prof",
        "professeur",
        "dr ",
    )
    WEAK_CUE_PHRASES = {"de", "selon", "d'apres", "d apres"}
    AUTHOR_WORK_FOLLOWERS = AuthorDetectorEn.AUTHOR_WORK_FOLLOWERS.union(
        {
            "analyse",
            "article",
            "donnees",
            "etude",
            "manuscrit",
            "metaanalyse",
            "modele",
            "papier",
            "prepublication",
            "resultats",
            "synthese",
            "travail",
            "oeuvre",
        }
    )
    INSTITUTION_FOLLOWERS = AuthorDetectorEn.INSTITUTION_FOLLOWERS.union(
        {
            "cabinet",
            "centre",
            "chaire",
            "clinique",
            "faculte",
            "hopital",
            "institut",
            "universite",
        }
    )
    AUTHOR_REFERENCE_VERBS = AuthorDetectorEn.AUTHOR_REFERENCE_VERBS.union(
        {
            "affirme",
            "argumente",
            "decrit",
            "dit",
            "ecrit",
            "ecrivait",
            "estime",
            "explique",
            "indique",
            "mentionne",
            "montre",
            "note",
            "observe",
            "propose",
            "releve",
            "souligne",
            "soutient",
            "trouve",
        }
    )
    AUTHOR_CUE_NON_NAME_TOKENS = AuthorDetectorEn.AUTHOR_CUE_NON_NAME_TOKENS.union(
        {
            "affirment",
            "affirme",
            "argumentent",
            "argumente",
            "decrivent",
            "decrit",
            "disent",
            "dit",
            "ecrivent",
            "ecrit",
            "estiment",
            "estime",
            "expliquent",
            "explique",
            "indiquent",
            "indique",
            "mentionnent",
            "mentionne",
            "montrent",
            "montre",
            "notent",
            "note",
            "observent",
            "observe",
            "proposent",
            "propose",
            "relevent",
            "releve",
            "soulignent",
            "souligne",
            "soutiennent",
            "soutient",
            "trouvent",
            "trouve",
        }
    )
    FRENCH_PERSON_CUE_PHRASES = frozenset({"auteur", "auteure", "auteurs", "autrices"})
    POSSESSIVE_NON_AUTHOR_FOLLOWERS = AuthorDetectorEn.POSSESSIVE_NON_AUTHOR_FOLLOWERS.union(
        {
            "gouvernement",
            "ministere",
            "politique",
            "presse",
            "public",
            "publique",
            "service",
            "services",
        }
    )
    POSSESSIVE_SKIP_TOKENS = STOP_WORDS.union(
        {
            "actuel",
            "actuelle",
            "actuelles",
            "anciens",
            "ancien",
            "ancienne",
            "dernier",
            "derniere",
            "integral",
            "integrale",
            "nouveau",
            "nouvelle",
            "premier",
            "premiere",
            "prepublication",
            "publie",
            "publiee",
        }
    )
    AUTHOR_LIST_JOINERS = {"and", "or", "et", "ou"}
    LOCATION_PREPOSITIONS = AuthorDetectorEn.LOCATION_PREPOSITIONS.union(
        {"au", "aux", "chez", "dans", "de", "sur"}
    )
    GREETING_TOKENS = AuthorDetectorEn.GREETING_TOKENS.union(
        {"bonjour", "bonsoir", "cher", "chere", "salut"}
    )
    SECOND_PERSON_TOKENS = AuthorDetectorEn.SECOND_PERSON_TOKENS.union(
        {"ta", "te", "tes", "toi", "ton", "tu", "vos", "votre", "vous"}
    )
    DIRECT_ADDRESS_FOLLOWERS = AuthorDetectorEn.DIRECT_ADDRESS_FOLLOWERS.union(
        {"merci", "svp"}
    )
    AUTHOR_PREFIX_SKIP_TOKENS = AuthorDetectorEn.AUTHOR_PREFIX_SKIP_TOKENS.union(
        {"avec", "chez"}
    )
    AFFILIATION_START_TOKENS = AuthorDetectorEn.AFFILIATION_START_TOKENS.union(
        {
            "centre",
            "chu",
            "clinique",
            "faculte",
            "hopital",
            "institut",
            "universite",
        }
    )
    AFFILIATION_LEAD_PREFIXES = AuthorDetectorEn.AFFILIATION_LEAD_PREFIXES + (
        "de la faculte de ",
        "de l'hopital ",
        "de l'institut de ",
        "de l'universite ",
        "de l universite ",
        "de la clinique ",
        "du centre de ",
        "du centre hospitalier universitaire ",
        "du chu ",
        "universite ",
    )
    COMMENTARY_ATTRIBUTION_VERBS = AuthorDetectorEn.COMMENTARY_ATTRIBUTION_VERBS.union(
        {
            "analyse",
            "commente",
            "etudie",
            "examine",
            "observe",
            "reagit",
            "regarde",
            "remarque",
            "voit",
            "verifie",
        }
    )
    COMMENTARY_REFERENCE_TOKENS = AuthorDetectorEn.COMMENTARY_REFERENCE_TOKENS.union(
        {
            "analyse",
            "article",
            "billet",
            "donnees",
            "etude",
            "fil",
            "papier",
            "rapport",
            "resultats",
            "travail",
        }
    )
    AFFILIATION_ENTITY_TOKENS = AuthorDetectorEn.AFFILIATION_ENTITY_TOKENS.union(
        {
            "centre",
            "clinique",
            "faculte",
            "hopital",
            "institut",
            "journal",
            "recherche",
            "science",
            "universite",
        }
    )
    PUBLICATION_FULL_NAME_TOKENS = AuthorDetectorEn.PUBLICATION_FULL_NAME_TOKENS.union(
        {
            "actualites",
            "editeur",
            "magazine",
            "presse",
            "revue",
            "societe",
        }
    )
    BIOGRAPHICAL_ROLE_TOKENS = AuthorDetectorEn.BIOGRAPHICAL_ROLE_TOKENS.union(
        {
            "chercheur",
            "chercheuse",
            "conseiller",
            "conseillere",
            "directeur",
            "directrice",
            "docteur",
            "doyen",
            "fondateur",
            "fondatrice",
            "membre",
            "ministre",
            "officiel",
            "porteparole",
            "president",
            "presidente",
            "professeure",
            "professeur",
            "responsable",
            "scientifique",
        }
    )
    BIOGRAPHICAL_VERB_TOKENS = AuthorDetectorEn.BIOGRAPHICAL_VERB_TOKENS.union(
        {
            "a",
            "avait",
            "est",
            "etaient",
            "etait",
            "occupe",
            "occupait",
            "sert",
            "servait",
            "sont",
            "travaille",
            "travaillait",
        }
    )
    CLAUSAL_SUBJECT_TOKENS = AuthorDetectorEn.CLAUSAL_SUBJECT_TOKENS.union(
        {"ce", "cela", "cet", "cette", "elle", "il", "qui"}
    )
    EDITORIAL_ROLE_PREFIXES = AuthorDetectorEn.EDITORIAL_ROLE_PREFIXES + (
        "editeur",
        "redacteur en chef",
        "redactrice en chef",
    )
    ADDRESS_CONNECTOR_TOKENS = AuthorDetectorEn.ADDRESS_CONNECTOR_TOKENS.union(
        {"a", "au", "aux", "chez", "dans", "de", "des", "du", "sur"}
    )
    SOURCE_ATTRIBUTION_PATTERNS = AuthorDetectorEn.SOURCE_ATTRIBUTION_PATTERNS + (
        r"publie\s+par",
        r"publiee\s+par",
        r"partage\s+par",
        r"relaye\s+par",
    )

    def _is_incomplete_titled_name_fragment(self, query: str, variant: str) -> bool:
        if not super()._is_incomplete_titled_name_fragment(query, variant):
            return False
        variant_toks = self._tokens(variant)
        variant_pattern = r"[\s.]+".join(re.escape(t) for t in variant_toks)
        title_regex = re.compile(r"(?i)\b(dr\.?|prof\.?|professeur)\b")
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
        if cue_phrase in self.FRENCH_PERSON_CUE_PHRASES:
            if self._is_soft_blocked(surname):
                return False
            if surname in self.AUTHOR_CUE_NON_NAME_TOKENS:
                return False
        return super()._passes_cue_phrase_context(query, query_tokens, surname, cue_phrase, surname_idx)

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.candidate_reranker = ComponentCandidateReranker(
            config,
            config.get("components", {}).get("author_detector_fr", {}),
            "author_detector_fr",
        )
