import re
from typing import Any, Dict, Optional, List

from src.utils.candidate_reranker import ComponentCandidateReranker

from .quote_detector import QuoteDetector


class QuoteDetectorDe(QuoteDetector):
    """
    German-specific QuoteDetector.

    Differences vs QuoteDetector:
    - Detects German quotation marks (e.g. „…“, »…«) in addition to straight quotes.
    - Reads component config from `components.quote_detector_de` and binds the reranker under
      the `quote_detector_de` namespace.
    """

    QUOTE_PATTERNS = [
        re.compile(r"\"([^\"]+)\""),
        # German / European quote marks
        re.compile(r"„([^“]+)“"),
        re.compile(r"‚([^‘]+)‘"),
        re.compile(r"»([^«]+)«"),
        re.compile(r"«([^»]+)»"),
        # Curly English quotes sometimes appear in German sources
        re.compile(r"“([^”]+)”"),
        re.compile(r"'([^']+)'"),
    ]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        # Re-bind the candidate reranker to its own config namespace.
        self.candidate_reranker = ComponentCandidateReranker(
            config,
            (config or {}).get("components", {}).get("quote_detector_de", {}),
            "quote_detector_de",
        )

    def set_collection(self, collection: Any):
        # Same as QuoteDetector.set_collection, but reads config from `quote_detector_de`.
        self.full_text_index.build(collection)
        self.query_debug = {}
        self.candidate_reranker.set_collection(collection)

        self._title_to_doc_ids = dict(self.full_text_index.title_to_doc_ids or {})
        self._title_key_to_signal_tokens = {}
        self._token_to_title_keys = {}
        self._too_common_title_tokens = set()

        comp_cfg = (self.config or {}).get("components", {}).get("quote_detector_de", {}) or {}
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

    def process(self, query: str, collection: Any) -> Optional[List[str]]:
        return super().process(query, collection)

