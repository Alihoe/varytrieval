import gzip
import hashlib
import pickle
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .base_component import BaseComponent
from src.config.config_loader import resolve_query_preprocessing_labels


class NamedEntityDetector(BaseComponent):
    """
    Precision-first detector that matches documents by overlapping Wikidata entity IDs.

    Unlike NamedEntityRetriever (which uses MeSH + soft scoring), this detector:
    - Links named entities to Wikidata QIDs via spacy-entity-linker
    - Only fires when multiple linked entities co-occur in both query and document
    - Abstains when the match set is too large (ambiguous) or too few entities are linked
    - Targets near-100% precision at the cost of recall

    Requires: pip install spacy-entity-linker && python -m spacy download en_core_web_sm
    """

    SPACY_MODEL = "en_core_web_sm"
    CACHE_VERSION = "v2"
    TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

    # Hard-coded strict defaults (precision-first)
    MIN_LINKED_QUERY_ENTITIES = 2   # query must have ≥ N Wikidata-linked entities
    MIN_SHARED_ENTITIES = 2         # doc must share ≥ N Wikidata QIDs with query
    MAX_MATCHING_DOCS = 5           # abstain if more than N docs pass the shared-entity gate
    MAX_CANDIDATES = 3              # return at most N candidates
    MAX_RARE_DOC_FRACTION = 0.10    # at least 1 shared entity must appear in ≤ this fraction of docs
    MIN_TOP_SHARED_ENTITIES = 3     # top candidate must share at least N entities
    REQUIRE_UNIQUE_TOP_CANDIDATE = True

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        component_cfg = config.get("components", {}).get("named_entity_detector", {})
        self.component_cfg = component_cfg
        self.component_name = "NamedEntityDetector"
        self.model_name = "named_entity_detector"

        self.min_linked_query_entities = int(
            component_cfg.get("min_linked_query_entities", self.MIN_LINKED_QUERY_ENTITIES)
        )
        self.min_shared_entities = int(
            component_cfg.get("min_shared_entities", self.MIN_SHARED_ENTITIES)
        )
        self.max_matching_docs = int(
            component_cfg.get("max_matching_docs", self.MAX_MATCHING_DOCS)
        )
        self.max_candidates = int(
            component_cfg.get("max_candidates", self.MAX_CANDIDATES)
        )
        self.max_rare_doc_fraction = float(
            component_cfg.get("max_rare_doc_fraction", self.MAX_RARE_DOC_FRACTION)
        )
        self.min_top_shared_entities = int(
            component_cfg.get("min_top_shared_entities", self.MIN_TOP_SHARED_ENTITIES)
        )
        self.require_unique_top_candidate = bool(
            component_cfg.get("require_unique_top_candidate", self.REQUIRE_UNIQUE_TOP_CANDIDATE)
        )

        self._nlp = None
        self.collection = None
        self.doc_entity_sets: Dict[str, Set[str]] = {}
        self.entity_doc_freq: Counter = Counter()
        self.index: Dict[str, Set[str]] = defaultdict(set)
        self._query_entity_cache: Dict[str, List[str]] = {}
        self._query_entity_cache_dirty = False
        self._last_batch_top_scores: Dict[str, float] = {}
        self.query_debug: Dict[str, Dict[str, Any]] = {}

        fields = config.get("data_selection", {}).get("collection_fields", ["title", "abstract"])
        dataset_name = Path(config.get("data", {}).get("base_dir", "data/ScientificWebDiscourse")).name
        self.dataset_name = dataset_name
        self.collection_fields = list(fields)
        self.query_field = str(config.get("data_selection", {}).get("query_field", "tweet_text"))

        norm_part = (
            "norm"
            if bool(config.get("preprocessing", {}).get("normalization", {}).get("enabled", False))
            else "raw"
        )
        query_labels = resolve_query_preprocessing_labels(config)
        query_part = "_".join(query_labels) if query_labels else "qraw"

        self.cache_root = (
            self.PROJECT_ROOT
            / "cache"
            / "named_entity_detector"
            / "wikidata"
            / dataset_name
            / "_".join(fields)
            / norm_part
            / query_part
        )
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.collection_cache_path = self._build_collection_cache_path()
        self.query_cache_paths = self._build_query_cache_paths()

    # ------------------------------------------------------------------
    # cache helpers
    # ------------------------------------------------------------------

    def _slug(self, value: str) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip()) or "unknown"

    def _cache_fingerprint(self, path: Path) -> str:
        resolved = path.resolve()
        stats = resolved.stat()
        payload = f"{resolved}|{stats.st_size}|{int(stats.st_mtime)}"
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

    def _build_collection_cache_path(self) -> Path:
        collection_file = (
            Path(self.config.get("data", {}).get("base_dir", "."))
            / self.config.get("data", {}).get("collection_file", "")
        )
        name = self._slug(collection_file.stem or "collection")
        fp = self._cache_fingerprint(collection_file) if collection_file.exists() else "adhoc"
        return (
            self.cache_root
            / "collection"
            / (
                f"wikidata_entities__ver={self.CACHE_VERSION}"
                f"__model={self._slug(self.SPACY_MODEL)}"
                f"__file={name}__fp={fp}.pkl.gz"
            )
        )

    def _build_query_cache_paths(self) -> Dict[str, Path]:
        base_dir = Path(self.config.get("data", {}).get("base_dir", "."))
        splits = {
            "train": self.config.get("data", {}).get("train_query_file"),
            "dev": self.config.get("data", {}).get("dev_query_file"),
            "test": self.config.get("data", {}).get("test_query_file"),
        }
        paths: Dict[str, Path] = {}
        for split, filename in splits.items():
            path = base_dir / str(filename or "")
            fp = self._cache_fingerprint(path) if path.exists() else "adhoc"
            paths[split] = (
                self.cache_root
                / "queries"
                / (
                    f"wikidata_query_entities"
                    f"__ver={self.CACHE_VERSION}"
                    f"__model={self._slug(self.SPACY_MODEL)}"
                    f"__split={split}"
                    f"__field={self._slug(self.query_field)}"
                    f"__fp={fp}.pkl.gz"
                )
            )
        paths["adhoc"] = (
            self.cache_root
            / "queries"
            / (
                f"wikidata_query_entities"
                f"__ver={self.CACHE_VERSION}"
                f"__model={self._slug(self.SPACY_MODEL)}"
                f"__split=adhoc"
                f"__field={self._slug(self.query_field)}.pkl.gz"
            )
        )
        return paths

    def _load_pickle_cache(self, path: Path) -> Dict[str, Any]:
        if not path.exists():
            return {}
        try:
            with gzip.open(path, "rb") as fh:
                payload = pickle.load(fh)
            return payload if isinstance(payload, dict) else {}
        except Exception:
            return {}

    def _save_pickle_cache(self, path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

    def _resolve_query_cache_path(self, dataset: str) -> Path:
        key = str(dataset or "adhoc").strip().lower()
        if key == "val":
            key = "dev"
        return self.query_cache_paths.get(key, self.query_cache_paths["adhoc"])

    # ------------------------------------------------------------------
    # NLP / entity linking
    # ------------------------------------------------------------------

    def _get_nlp(self):
        if self._nlp is not None:
            return self._nlp

        try:
            import spacy
        except ImportError as exc:
            raise RuntimeError(
                "NamedEntityDetector requires spaCy. Install with: pip install spacy"
            ) from exc

        try:
            self._nlp = spacy.load(self.SPACY_MODEL)
        except OSError as exc:
            raise RuntimeError(
                f"NamedEntityDetector requires the spaCy model '{self.SPACY_MODEL}'. "
                f"Install it with: python -m spacy download {self.SPACY_MODEL}"
            ) from exc

        try:
            if "entityLinker" not in self._nlp.pipe_names:
                self._nlp.add_pipe("entityLinker", last=True)
        except Exception as exc:
            raise RuntimeError(
                "NamedEntityDetector requires 'spacy-entity-linker' for Wikidata linking. "
                "Install it with: pip install spacy-entity-linker"
            ) from exc

        return self._nlp

    def _extract_wikidata_qids(self, text: str) -> List[str]:
        """Run NER + Wikidata linking on text; return list of QID strings like 'Q76'."""
        doc = self._get_nlp()(unicodedata.normalize("NFKC", str(text or ""))[:8000])
        qids: List[str] = []

        def _append_qid(raw_qid: Any) -> None:
            qid = str(raw_qid or "").strip()
            if not qid:
                return
            if not qid.startswith("Q"):
                qid = f"Q{qid}"
            qids.append(qid)

        # spacy-entity-linker stores resolved Wikidata entities on the document-level
        # `doc._.linkedEntities` collection. Older code looked for a non-existent
        # span attribute (`ent._.linkedTo`), which caused the detector to never emit
        # any entities.
        linked_entities = getattr(doc._, "linkedEntities", None)
        if linked_entities:
            for linked in linked_entities:
                try:
                    _append_qid(linked.get_id())
                except Exception:
                    continue

        # Keep a span-level fallback for compatibility with alternative linker outputs.
        if not qids:
            for ent in doc.ents:
                linked_entities = getattr(ent._, "linkedEntities", None)
                if not linked_entities:
                    continue
                for linked in linked_entities:
                    try:
                        _append_qid(linked.get_id())
                    except Exception:
                        continue

        return qids

    def _select_document_text(self, paper: Dict[str, Any]) -> str:
        if paper.get("processed_text"):
            return str(paper["processed_text"])
        return str(paper.get("combined_text", "") or "")

    # ------------------------------------------------------------------
    # query entity extraction (with cache)
    # ------------------------------------------------------------------

    def _extract_query_entities(
        self, query: str, dataset: str = "adhoc", query_id: Optional[str] = None
    ) -> List[str]:
        cache_key = str(query_id) if query_id is not None else str(query)
        cached = self._query_entity_cache.get(cache_key)
        if cached is not None:
            return list(cached)
        qids = self._extract_wikidata_qids(query)
        self._query_entity_cache[cache_key] = list(qids)
        self._query_entity_cache_dirty = True
        return qids

    def _flush_query_cache(self, dataset: str) -> None:
        if not self._query_entity_cache_dirty:
            return
        cache_path = self._resolve_query_cache_path(dataset)
        existing = self._load_pickle_cache(cache_path)
        merged = {**existing, **self._query_entity_cache}
        self._save_pickle_cache(cache_path, merged)
        self._query_entity_cache_dirty = False

    # ------------------------------------------------------------------
    # collection indexing
    # ------------------------------------------------------------------

    def set_collection(self, collection: Any) -> None:
        self.collection = collection
        self.doc_entity_sets = {}
        self.entity_doc_freq = Counter()
        self.index = defaultdict(set)
        self.query_debug = {}

        cached_payload = self._load_pickle_cache(self.collection_cache_path)
        cached_docs: Dict[str, List[str]] = (
            cached_payload.get("documents", {}) if isinstance(cached_payload, dict) else {}
        )
        cache_updated = not bool(cached_docs)

        total = len(collection)
        start = time.time()
        print(
            f"NamedEntityDetector[wikidata]: building Wikidata entity index for {total} documents...",
            flush=True,
        )
        if cached_docs:
            print(
                f"NamedEntityDetector[wikidata]: loaded {len(cached_docs)} cached document entity sets",
                flush=True,
            )

        for idx, paper in enumerate(collection, start=1):
            doc_id = paper.get("cord_uid")
            if not doc_id:
                continue

            qids = cached_docs.get(doc_id)
            if qids is None:
                qids = self._extract_wikidata_qids(self._select_document_text(paper))
                cached_docs[doc_id] = list(qids)
                cache_updated = True

            qid_set = set(qids)
            self.doc_entity_sets[doc_id] = qid_set
            for qid in qid_set:
                self.entity_doc_freq[qid] += 1
                self.index[qid].add(doc_id)

            if idx % 100 == 0 or idx == total:
                elapsed = time.time() - start
                print(
                    f"NamedEntityDetector[wikidata]: indexed {idx}/{total} in {elapsed:.1f}s",
                    flush=True,
                )

        if cache_updated:
            self._save_pickle_cache(
                self.collection_cache_path,
                {
                    "dataset": self.dataset_name,
                    "collection_fields": self.collection_fields,
                    "documents": cached_docs,
                },
            )

    # ------------------------------------------------------------------
    # precision gates
    # ------------------------------------------------------------------

    def _is_rare_entity(self, qid: str) -> bool:
        total_docs = max(1, len(self.doc_entity_sets))
        return (self.entity_doc_freq.get(qid, 0) / total_docs) <= self.max_rare_doc_fraction

    def _detect(
        self, query: str, dataset: str = "adhoc", query_id: Optional[str] = None
    ) -> Tuple[Optional[List[Tuple[str, int]]], Dict[str, Any]]:
        """
        Core precision-gated detection.

        Returns (ranked_candidates, debug_info) where ranked_candidates is None
        if any gate fails (component abstains), or a list of (doc_id, shared_count)
        sorted by descending shared_count.
        """
        debug: Dict[str, Any] = {}

        query_qids = set(self._extract_query_entities(query, dataset=dataset, query_id=query_id))
        debug["query_qids"] = sorted(query_qids)

        # Gate 1: enough linked entities in query
        if len(query_qids) < self.min_linked_query_entities:
            debug["abstain_reason"] = "too_few_linked_query_entities"
            return None, debug

        # Candidate set: docs that share at least one QID with the query
        candidate_ids: Set[str] = set()
        for qid in query_qids:
            candidate_ids.update(self.index.get(qid, set()))

        if not candidate_ids:
            debug["abstain_reason"] = "no_candidates"
            return None, debug

        # Score each candidate
        accepted: List[Tuple[str, int, Set[str]]] = []
        for doc_id in candidate_ids:
            doc_qids = self.doc_entity_sets.get(doc_id, set())
            shared = query_qids & doc_qids

            # Gate 2: minimum shared entities
            if len(shared) < self.min_shared_entities:
                continue

            # Gate 3: at least one shared entity must be rare
            if not any(self._is_rare_entity(qid) for qid in shared):
                continue

            accepted.append((doc_id, len(shared), shared))

        if not accepted:
            debug["abstain_reason"] = "no_accepted_candidates"
            return None, debug

        # Gate 4: too many matches → ambiguous → abstain
        if len(accepted) > self.max_matching_docs:
            debug["abstain_reason"] = "too_many_matching_docs"
            debug["matching_doc_count"] = len(accepted)
            return None, debug

        ranked = sorted(accepted, key=lambda t: (-t[1], t[0]))
        top_shared_count = ranked[0][1]
        debug["top_shared_count"] = top_shared_count

        if top_shared_count < self.min_top_shared_entities:
            debug["abstain_reason"] = "top_candidate_not_specific_enough"
            debug["matching_doc_count"] = len(ranked)
            return None, debug

        if self.require_unique_top_candidate and len(ranked) > 1 and ranked[1][1] >= top_shared_count:
            debug["abstain_reason"] = "top_candidate_not_unique"
            debug["matching_doc_count"] = len(ranked)
            return None, debug

        debug["candidates"] = [
            {"doc_id": doc_id, "shared_count": cnt, "shared_qids": sorted(qids)}
            for doc_id, cnt, qids in ranked
        ]
        return [(doc_id, cnt) for doc_id, cnt, _ in ranked], debug

    # ------------------------------------------------------------------
    # BaseComponent interface
    # ------------------------------------------------------------------

    def process(
        self, query: str, collection: Any, dataset: str = "test"
    ) -> Optional[List[str]]:
        active_query_id = str(getattr(self, "_active_query_id", "") or "")
        ranked, debug = self._detect(query, dataset=dataset)

        if active_query_id:
            self.query_debug[active_query_id] = debug

        if ranked is None:
            return None

        top_k = min(self.get_candidate_top_k(), self.max_candidates)
        return [doc_id for doc_id, _ in ranked[:top_k]]

    def process_without_threshold(
        self, query: str, collection: Any, dataset: str = "test"
    ) -> Optional[List[str]]:
        return self.process(query, collection, dataset=dataset)

    def calculate_similarity(
        self, query: str, collection: Any, target_paper_id: str, dataset: str = "test"
    ) -> float:
        return 1.0

    def process_queries_batch(
        self, queries: Dict[str, str], collection: Any, dataset: str = "test"
    ) -> Dict[str, List[str]]:
        results: Dict[str, List[str]] = {}
        self._last_batch_top_scores = {}
        self.query_debug = {}
        accepted_count = 0

        # Pre-load query entity cache
        cache_path = self._resolve_query_cache_path(dataset)
        self._query_entity_cache = self._load_pickle_cache(cache_path)
        self._query_entity_cache_dirty = False
        if self._query_entity_cache:
            print(
                f"NamedEntityDetector[wikidata]: loaded {len(self._query_entity_cache)} "
                "cached query entity sets",
                flush=True,
            )

        total = len(queries)
        start = time.time()
        print(
            f"NamedEntityDetector[wikidata]: processing {total} queries "
            f"(min_linked={self.min_linked_query_entities}, "
            f"min_shared={self.min_shared_entities}, "
            f"max_docs={self.max_matching_docs})...",
            flush=True,
        )

        for idx, (query_id, query_text) in enumerate(queries.items(), start=1):
            setattr(self, "_active_query_id", str(query_id or ""))
            ranked, debug = self._detect(query_text, dataset=dataset, query_id=query_id)
            self.query_debug[str(query_id)] = debug

            if ranked is not None:
                self._last_batch_top_scores[query_id] = float(ranked[0][1])
                top_k = min(self.get_candidate_top_k(), self.max_candidates)
                results[query_id] = [doc_id for doc_id, _ in ranked[:top_k]]
                accepted_count += 1

            if idx % 50 == 0 or idx == total:
                elapsed = time.time() - start
                print(
                    f"NamedEntityDetector[wikidata]: {idx}/{total} "
                    f"(accepted {accepted_count}, elapsed {elapsed:.1f}s)",
                    flush=True,
                )

        self._flush_query_cache(dataset)
        return results
