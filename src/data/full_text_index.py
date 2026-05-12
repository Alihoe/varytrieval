import gzip
import pickle
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


class FullTextIndex:
    VERSION = 2
    TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
    MULTISPACE_PATTERN = re.compile(r"\s+")
    PUNCT_SPACE_PATTERN = re.compile(r"\s*([,.;:!?(){}\[\]\"'])\s*")
    REFERENCES_PATTERN = re.compile(r"(?is)\breferences\b[\s:]*")

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.doc_ids: List[str] = []
        self.title_norm: List[str] = []
        # Normalized title -> list of doc_ids (useful for grouping preprint/journal duplicates).
        self.title_to_doc_ids: Dict[str, List[str]] = {}
        self.full_text_gz: List[bytes] = []
        self.token_postings: Dict[str, List[int]] = {}
        self.doc_id_to_idx: Dict[str, int] = {}
        self._full_text_cache: Dict[int, str] = {}

        dataset_name = Path(config["data"]["base_dir"]).name
        cache_dir = Path("cache") / "full_text_index" / dataset_name
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = cache_dir / "quote_full_text_index.pkl.gz"
        self.store_path = Path("cache") / "full_texts" / dataset_name / "full_texts.sqlite"

    def _normalize_spacing(self, text: str) -> str:
        text = self.PUNCT_SPACE_PATTERN.sub(r" \1 ", text)
        text = self.MULTISPACE_PATTERN.sub(" ", text).strip()
        return text

    def _normalize_text(self, text: str) -> str:
        norm = unicodedata.normalize("NFKC", str(text).lower())
        norm = self._normalize_spacing(norm)
        return self.MULTISPACE_PATTERN.sub(" ", norm).strip()

    def _remove_references(self, text: str) -> str:
        t = str(text or "")
        m = self.REFERENCES_PATTERN.search(t)
        if not m:
            return t
        return t[:m.start()]

    def _tokenize(self, text: str) -> List[str]:
        return self.TOKEN_PATTERN.findall(text)

    def _compress_text(self, text: str) -> bytes:
        return gzip.compress(text.encode("utf-8"), compresslevel=6)

    def _decompress_text(self, idx: int) -> str:
        cached = self._full_text_cache.get(idx)
        if cached is not None:
            return cached
        blob = self.full_text_gz[idx]
        if not blob:
            self._full_text_cache[idx] = ""
            return ""
        text = gzip.decompress(blob).decode("utf-8", errors="ignore")
        self._full_text_cache[idx] = text
        return text

    def _load_cache(self) -> bool:
        if not self.cache_file.exists():
            return False
        try:
            with gzip.open(self.cache_file, "rb") as f:
                data = pickle.load(f)
            if data.get("version") != self.VERSION:
                return False
            self.doc_ids = data["doc_ids"]
            self.title_norm = data["title_norm"]
            self.full_text_gz = data["full_text_gz"]
            self.token_postings = data["token_postings"]
            self.doc_id_to_idx = {doc_id: i for i, doc_id in enumerate(self.doc_ids)}
            self._rebuild_title_map()
            return True
        except Exception:
            return False

    def _rebuild_title_map(self) -> None:
        self.title_to_doc_ids = {}
        for doc_id, t in zip(self.doc_ids, self.title_norm):
            title = str(t or "").strip()
            if not title:
                continue
            self.title_to_doc_ids.setdefault(title, []).append(str(doc_id))

    def get_title_norm(self, doc_id: str) -> str:
        idx = self.doc_id_to_idx.get(str(doc_id))
        if idx is None:
            return ""
        return str(self.title_norm[idx] or "")

    def _save_cache(self):
        payload = {
            "version": self.VERSION,
            "doc_ids": self.doc_ids,
            "title_norm": self.title_norm,
            "full_text_gz": self.full_text_gz,
            "token_postings": self.token_postings,
        }
        with gzip.open(self.cache_file, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    def _load_store_map(self, needed_ids: Set[str]) -> Dict[str, bytes]:
        out: Dict[str, bytes] = {}
        if not self.store_path.exists():
            return out
        conn = sqlite3.connect(str(self.store_path))
        try:
            conn.row_factory = sqlite3.Row
            for row in conn.execute("SELECT cord_uid, text_gz FROM docs WHERE status = 1"):
                doc_id = str(row["cord_uid"])
                if doc_id in needed_ids:
                    out[doc_id] = row["text_gz"]
        finally:
            conn.close()
        return out

    def build(self, collection: List[Dict[str, Any]]):
        if self._load_cache():
            return

        needed_ids = {str(doc.get("cord_uid", "")) for doc in collection if doc.get("cord_uid")}
        full_text_map = self._load_store_map(needed_ids)

        self.doc_ids = []
        self.title_norm = []
        self.title_to_doc_ids = {}
        self.full_text_gz = []
        self.token_postings = {}
        self.doc_id_to_idx = {}
        self._full_text_cache = {}

        for i, doc in enumerate(collection):
            doc_id = str(doc.get("cord_uid", ""))
            if not doc_id:
                continue
            title = self._normalize_text(str(doc.get("title", "") or ""))
            raw_blob = full_text_map.get(doc_id, b"")
            if raw_blob:
                raw_full = gzip.decompress(raw_blob).decode("utf-8", errors="ignore")
                full_no_refs = self._remove_references(raw_full)
                full_norm = self._normalize_text(full_no_refs)
            else:
                full_norm = ""
            self.doc_id_to_idx[doc_id] = len(self.doc_ids)
            self.doc_ids.append(doc_id)
            self.title_norm.append(title)
            self.full_text_gz.append(self._compress_text(full_norm) if full_norm else b"")

            token_source = f"{title} {full_norm}".strip()
            uniq_tokens = set(self._tokenize(token_source))
            idx = len(self.doc_ids) - 1
            for tok in uniq_tokens:
                self.token_postings.setdefault(tok, []).append(idx)

        for tok in self.token_postings:
            self.token_postings[tok].sort()
        self._rebuild_title_map()
        self._save_cache()

    def find_docs_with_exact_quote(self, normalized_quote: str) -> List[str]:
        quote = str(normalized_quote or "").strip()
        if not quote:
            return []
        tokens = list(dict.fromkeys(self._tokenize(quote)))
        if not tokens:
            return []

        lists = [self.token_postings.get(t, []) for t in tokens if self.token_postings.get(t)]
        if not lists:
            return []
        lists.sort(key=len)
        candidates = set(lists[0])
        for plist in lists[1:3]:
            candidates.intersection_update(plist)
            if not candidates:
                return []

        out: List[str] = []
        for idx in candidates:
            if quote in self.title_norm[idx]:
                out.append(self.doc_ids[idx])
                continue
            full_text = self._decompress_text(idx)
            if full_text and quote in full_text:
                out.append(self.doc_ids[idx])
        return out
