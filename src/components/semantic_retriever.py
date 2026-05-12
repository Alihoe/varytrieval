import numpy as np
from sentence_transformers import SentenceTransformer
from .base_component import BaseComponent
from typing import Dict, List, Any, Optional
import time
import os
import pickle
import gzip
import shutil
import unicodedata
import re
import zipfile
import hashlib
from pathlib import Path
from src.config.config_loader import (
    resolve_collection_cache_namespace,
    resolve_dataset_cache_namespace,
    resolve_training_data_source,
    resolve_fine_tune_method,
    resolve_fine_tune_profile,
    resolve_fine_tune_profile_aliases,
    resolve_dataset_artifact_namespace,
    resolve_dataset_legacy_artifact_namespaces,
    resolve_fine_tuning_source_profile,
)
from src.utils.semantic_model_utils import resolve_encoder_model_names, semantic_model_safe_id
from src.utils.cache_namespaces import (
    cache_slug,
    semantic_cache_dataset_dir,
    semantic_query_cache_dataset_dir,
    semantic_collection_namespace_parts,
    semantic_query_namespace_parts,
    normalize_dataset_split,
    legacy_semantic_collection_suffix,
    legacy_semantic_query_suffixes,
    legacy_semantic_fields_dir,
    semantic_legacy_cache_dataset_dirs,
    semantic_field_bound_query_namespaced_cache_dataset_dirs,
    semantic_namespaced_cache_dataset_dirs,
    semantic_query_namespaced_cache_dataset_dirs,
)


class SemanticRetriever(BaseComponent):
    def __init__(self, config: Dict[str, Any], model_name: str):
        super().__init__(config)
        self.model_name = model_name
        self.model_cfg = config['semantic_models'][model_name]
        self.is_dual_encoder, self.query_model_name, self.document_model_name = resolve_encoder_model_names(
            model_name,
            self.model_cfg
        )
        self.model = None
        self.query_model = None
        self.document_model = None
        self.embeddings = None
        self.collection_ids = None
        self.query_embeddings_cache = {}
        self.queries_cache_loaded = False
        self.queries_cache_modified = False
        self.current_dataset = None
        self.chunking_enabled = config.get('retrieval_chunking', {}).get('enabled', False)
        self.overlap_size = config.get('retrieval_chunking', {}).get('overlap_size', 100)
        self.tokenizer = None
        self.query_tokenizer = None
        self.document_tokenizer = None
        model_safe_id = semantic_model_safe_id(model_name, self.model_cfg)
        self.cache_model_id = model_safe_id
        self.component_name = f"SemanticRetriever_{model_safe_id}"
        retrieval_cfg = config.get('retrieval', {})
        self.fine_tune = self.model_cfg.get('fine_tune', False)
        self.fine_tune_method = resolve_fine_tune_method(self.model_cfg)
        self.data_source = resolve_training_data_source(self.model_cfg)
        self.fine_tune_profile = resolve_fine_tune_profile(self.model_cfg)
        self.encode_batch_size = self.model_cfg.get(
            'batch_size',
            retrieval_cfg.get('semantic_batch_size', 32)
        )
        self.min_encode_batch_size = self.model_cfg.get(
            'min_batch_size',
            retrieval_cfg.get('semantic_min_batch_size', 1)
        )
        self.max_seq_length = self.model_cfg.get(
            'max_seq_length',
            retrieval_cfg.get('semantic_max_seq_length')
        )
        self.device = self.model_cfg.get('device', retrieval_cfg.get('device', 'auto'))
        self.use_remote_adapter = bool(self.model_cfg.get('use_remote_adapter', False))
        self.remote_adapter_model_name = self.model_cfg.get('remote_adapter_model_name')
        self.remote_adapter_base_model_name = self.model_cfg.get('remote_adapter_base_model_name')
        self.query_remote_adapter_model_name = self.model_cfg.get('query_remote_adapter_model_name')
        self.query_remote_adapter_base_model_name = self.model_cfg.get('query_remote_adapter_base_model_name')
        # Optional: allow loading base/finetuned models from local disk (offline-friendly).
        # - local_model_path: base SentenceTransformer dir to load instead of a HF id.
        # - local_finetuned_model_path: full fine-tuned SentenceTransformer dir to load when fine_tune_method=full.
        #   Can be a string path or a dict mapping dataset_profile -> path.
        self.local_model_path = self.model_cfg.get('local_model_path')
        self.local_finetuned_model_path = self.model_cfg.get('local_finetuned_model_path')
        self.fine_tuning_source_profile = resolve_fine_tuning_source_profile(config, self.model_cfg)
        self.fine_tuning_source_namespace = resolve_dataset_artifact_namespace(self.fine_tuning_source_profile)
        self.fine_tuning_source_namespaces = resolve_dataset_legacy_artifact_namespaces(
            self.fine_tuning_source_profile
        )
        self.adapter_root = Path('adapters') / self.fine_tuning_source_namespace / model_safe_id
        adapter_dir = self.adapter_root / f"finetuned_{self.fine_tune_profile}"
        self.adapter_path = adapter_dir
        resolved_adapter_dir = self._resolve_existing_adapter_dir()
        resolved_local_full_dir = self._resolve_local_full_finetuned_dir()
        self.cache_revision = self._resolve_cache_revision(
            resolved_adapter_dir=resolved_adapter_dir,
            resolved_local_full_dir=resolved_local_full_dir,
        )
        self.cache_reference_mtime = self._resolve_cache_reference_mtime(
            resolved_adapter_dir=resolved_adapter_dir,
            resolved_local_full_dir=resolved_local_full_dir,
        )
        if self.fine_tune:
            # If a local full checkpoint is configured, keep the cache label stable (requested profile),
            # even if no adapters/archives exist under adapters/.
            if resolved_local_full_dir is not None:
                self.active_fine_tune_profile = self.fine_tune_profile
            else:
                self.active_fine_tune_profile = resolved_adapter_dir.name.replace("finetuned_", "")
        else:
            self.active_fine_tune_profile = "base"
        cache_base = semantic_cache_dataset_dir(config)
        query_cache_base = semantic_query_cache_dataset_dir(config)
        self.encoder_cache_variant = self._resolve_encoder_cache_variant(
            resolved_adapter_dir=resolved_adapter_dir,
            resolved_local_full_dir=resolved_local_full_dir,
        )
        self.collection_cache_dir = (
            cache_base
            / Path(*semantic_collection_namespace_parts(config))
            / self.encoder_cache_variant
            / model_safe_id
        )
        self.query_cache_variant = self._resolve_query_cache_variant()
        self.query_cache_root = query_cache_base / self.query_cache_variant / model_safe_id
        self.collection_cache_dir.mkdir(parents=True, exist_ok=True)
        self.adapter_path.mkdir(parents=True, exist_ok=True)
        self.processed_count = 0
        self._last_batch_top_scores = {}

    def _resolve_local_full_finetuned_dir(self) -> Optional[Path]:
        """
        Returns a local SentenceTransformer directory for full fine-tuned checkpoints if configured and present.
        """
        if not (self.fine_tune and self.fine_tune_method == "full"):
            return None
        value = self.local_finetuned_model_path
        selected: Optional[str] = None
        if isinstance(value, dict):
            dataset_key = str(self.fine_tuning_source_profile or "").strip().lower()
            dataset_value = value.get(dataset_key, value.get("default"))
            if isinstance(dataset_value, dict):
                # Support selecting different local checkpoints based on the requested fine-tune profile.
                # Examples:
                # local_finetuned_model_path:
                #   sciweb2026_en:
                #     full_five: "path/to/model"
                #     full_one: "path/to/model"
                #   default:
                #     full_five: "path/to/model"
                profile_key = str(self.fine_tune_profile or "").strip().lower()
                fallback_profile_key = profile_key.replace("full_", "", 1) if profile_key.startswith("full_") else ""
                selected = (
                    dataset_value.get(profile_key)
                    or (dataset_value.get(fallback_profile_key) if fallback_profile_key else None)
                    or dataset_value.get("default")
                )
            elif isinstance(dataset_value, str):
                selected = dataset_value
        elif isinstance(value, str):
            selected = value
        if not selected:
            return None
        candidate = Path(str(selected))
        if not candidate.exists():
            return None
        # Treat as a usable SentenceTransformer checkpoint only if it looks like a model dir.
        if not (candidate / "config.json").exists():
            return None
        if not ((candidate / "model.safetensors").exists() or (candidate / "pytorch_model.bin").exists()):
            return None
        if candidate.name.startswith("finetuned_") and candidate.parent == self.adapter_root:
            parent_candidate = candidate.parent
            if (
                self._is_sentence_transformer_dir(parent_candidate)
                and self._checkpoint_content_signature(parent_candidate)
                == self._checkpoint_content_signature(candidate)
            ):
                return parent_candidate
        return candidate

    @staticmethod
    def _is_sentence_transformer_dir(path: Path) -> bool:
        if not path.exists():
            return False
        if not (path / "config.json").exists():
            return False
        return (path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists()

    @staticmethod
    def _sampled_file_signature(path: Path, *, sample_size: int = 65536) -> str:
        try:
            stat = path.stat()
        except OSError:
            return f"{path.name}:missing"

        digest = hashlib.sha1()
        digest.update(path.name.encode("utf-8"))
        digest.update(str(stat.st_size).encode("utf-8"))
        try:
            with path.open("rb") as handle:
                if stat.st_size <= sample_size * 3:
                    digest.update(handle.read())
                else:
                    digest.update(handle.read(sample_size))
                    middle_offset = max(0, (stat.st_size // 2) - (sample_size // 2))
                    handle.seek(middle_offset)
                    digest.update(handle.read(sample_size))
                    handle.seek(-sample_size, os.SEEK_END)
                    digest.update(handle.read(sample_size))
        except OSError:
            return f"{path.name}:{stat.st_size}:unreadable"
        return f"{path.name}:{stat.st_size}:{digest.hexdigest()[:16]}"

    def _checkpoint_content_signature(self, path: Path) -> str:
        important_files = [
            "config.json",
            "config_sentence_transformers.json",
            "modules.json",
            "model.safetensors",
            "pytorch_model.bin",
            "1_Pooling/config.json",
            "2_Normalize/config.json",
            "training_metadata.json",
        ]
        signatures = []
        for rel_path in important_files:
            file_path = path / rel_path
            if file_path.exists():
                signatures.append(self._sampled_file_signature(file_path))
        return "|".join(signatures)

    def _candidate_adapter_roots(self) -> List[Path]:
        roots: List[Path] = []
        for namespace in self.fine_tuning_source_namespaces:
            candidate = Path("adapters") / namespace / self.cache_model_id
            if candidate not in roots:
                roots.append(candidate)
        return roots

    def _candidate_adapter_dirs(self) -> List[Path]:
        candidates: List[Path] = []
        for root in self._candidate_adapter_roots():
            for profile in resolve_fine_tune_profile_aliases(self.model_cfg):
                candidate = root / f"finetuned_{profile}"
                if candidate not in candidates:
                    candidates.append(candidate)
        return candidates

    def _resolve_existing_adapter_dir(self) -> Path:
        for candidate in self._candidate_adapter_dirs():
            if candidate.exists() and any(candidate.iterdir()):
                return candidate
        return self.adapter_path

    @staticmethod
    def _path_metadata_signature(path: Path) -> str:
        try:
            stat = path.stat()
        except OSError:
            return f"{path.name}:missing"
        return f"{path.name}:{stat.st_size}:{int(stat.st_mtime)}"

    def _resolve_cache_revision(
        self,
        *,
        resolved_adapter_dir: Path,
        resolved_local_full_dir: Optional[Path],
    ) -> str:
        if not self.fine_tune:
            return ""

        target_dir = resolved_local_full_dir or resolved_adapter_dir
        if not target_dir.exists():
            return ""

        signature_parts = [str(target_dir.resolve())]
        important_files = [
            target_dir / "config.json",
            target_dir / "config_sentence_transformers.json",
            target_dir / "modules.json",
            target_dir / "model.safetensors",
            target_dir / "pytorch_model.bin",
            target_dir / "1_Pooling" / "config.json",
            target_dir / "2_Normalize" / "config.json",
            target_dir / "training_metadata.json",
        ]
        for file_path in important_files:
            if file_path.exists():
                signature_parts.append(self._path_metadata_signature(file_path))

        if len(signature_parts) == 1:
            return ""
        payload = "|".join(signature_parts)
        return cache_slug(hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10])

    def _resolve_cache_reference_mtime(
        self,
        *,
        resolved_adapter_dir: Path,
        resolved_local_full_dir: Optional[Path],
    ) -> float:
        if not self.fine_tune:
            return 0.0

        target_dir = resolved_local_full_dir or resolved_adapter_dir
        if not target_dir.exists():
            return 0.0

        max_mtime = 0.0
        important_files = [
            target_dir / "config.json",
            target_dir / "config_sentence_transformers.json",
            target_dir / "modules.json",
            target_dir / "model.safetensors",
            target_dir / "pytorch_model.bin",
            target_dir / "1_Pooling" / "config.json",
            target_dir / "2_Normalize" / "config.json",
            target_dir / "training_metadata.json",
        ]
        for file_path in important_files:
            if not file_path.exists():
                continue
            try:
                max_mtime = max(max_mtime, file_path.stat().st_mtime)
            except OSError:
                continue
        return max_mtime

    def _resolve_encoder_cache_variant(
        self,
        *,
        resolved_adapter_dir: Path,
        resolved_local_full_dir: Optional[Path],
    ) -> str:
        if self.fine_tune:
            source_tag = cache_slug(self.fine_tuning_source_namespace)
            variant = f"finetuned={self.active_fine_tune_profile}__src={source_tag}"
            if self.cache_revision:
                variant = f"{variant}__rev={self.cache_revision}"
            return variant
        return "finetuned=base"

    def _encoder_cache_variants_for_lookup(self) -> List[str]:
        variants: List[str] = []

        def add(value: str) -> None:
            if value and value not in variants:
                variants.append(value)

        if not self.fine_tune:
            add("finetuned=base")
            return variants

        if getattr(self, "cache_revision", ""):
            add(self.encoder_cache_variant)
            return variants

        source_tag = cache_slug(self.fine_tuning_source_namespace)
        profile_aliases = resolve_fine_tune_profile_aliases(self.model_cfg)
        profile_variants = [f"finetuned={profile}__src={source_tag}" for profile in profile_aliases]
        for variant in profile_variants:
            add(variant)
        for profile in profile_aliases:
            add(f"finetuned={profile}")

        for cache_base in semantic_namespaced_cache_dataset_dirs(self.config):
            namespace_root = cache_base / Path(*semantic_collection_namespace_parts(self.config))
            if not namespace_root.exists():
                continue
            for variant in profile_variants:
                for candidate in sorted(namespace_root.glob(f"{variant}__rev=*")):
                    if candidate.is_dir():
                        add(candidate.name)
            for profile in profile_aliases:
                for candidate in sorted(namespace_root.glob(f"finetuned={profile}__rev=*")):
                    if candidate.is_dir():
                        add(candidate.name)
                for candidate in sorted(namespace_root.glob(f"finetuned={profile}__src=*")):
                    if candidate.is_dir():
                        add(candidate.name)
                for candidate in sorted(namespace_root.glob(f"finetuned={profile}__src=*__rev=*")):
                    if candidate.is_dir():
                        add(candidate.name)

        return variants

    def _resolve_query_cache_variant(self) -> str:
        # Query caches can be polluted by older namespace rules even when collection caches are still valid.
        # Version them independently so we can invalidate query caches without touching collection caches.
        if self.fine_tune:
            return f"{self.encoder_cache_variant}__qcache=v2"
        return self.encoder_cache_variant

    def _query_cache_variants_for_lookup(self) -> List[str]:
        variants: List[str] = []

        def add(value: str) -> None:
            if value and value not in variants:
                variants.append(value)

        add(self.query_cache_variant)
        if not self.fine_tune:
            return variants

        if getattr(self, "cache_revision", ""):
            add(self.encoder_cache_variant)
            return variants

        source_tag = cache_slug(self.fine_tuning_source_namespace)
        profile_aliases = resolve_fine_tune_profile_aliases(self.model_cfg)
        profile_variants = [f"finetuned={profile}__src={source_tag}" for profile in profile_aliases]
        for variant in profile_variants:
            add(f"{variant}__qcache=v2")
            add(variant)
            add(f"{variant}__qcache=v1")
        for profile in profile_aliases:
            add(f"finetuned={profile}__qcache=v2")
            add(f"finetuned={profile}")
            add(f"finetuned={profile}__qcache=v1")

        query_roots = semantic_query_namespaced_cache_dataset_dirs(self.config)
        field_roots = semantic_field_bound_query_namespaced_cache_dataset_dirs(self.config)
        for root in list(query_roots) + list(field_roots):
            if not root.exists():
                continue
            for variant in profile_variants:
                for candidate in sorted(root.glob(f"{variant}__rev=*")):
                    if candidate.is_dir():
                        add(candidate.name)
                for candidate in sorted(root.glob(f"{variant}__rev=*__qcache=v2")):
                    if candidate.is_dir():
                        add(candidate.name)
                for candidate in sorted(root.glob(f"{variant}__rev=*__qcache=v1")):
                    if candidate.is_dir():
                        add(candidate.name)
            for profile in profile_aliases:
                for candidate in sorted(root.glob(f"finetuned={profile}__rev=*")):
                    if candidate.is_dir():
                        add(candidate.name)
                for candidate in sorted(root.glob(f"finetuned={profile}__rev=*__qcache=v2")):
                    if candidate.is_dir():
                        add(candidate.name)
                for candidate in sorted(root.glob(f"finetuned={profile}__rev=*__qcache=v1")):
                    if candidate.is_dir():
                        add(candidate.name)
                for candidate in sorted(root.glob(f"finetuned={profile}__src=*")):
                    if candidate.is_dir():
                        add(candidate.name)
                for candidate in sorted(root.glob(f"finetuned={profile}__src=*__qcache=v2")):
                    if candidate.is_dir():
                        add(candidate.name)
                for candidate in sorted(root.glob(f"finetuned={profile}__src=*__qcache=v1")):
                    if candidate.is_dir():
                        add(candidate.name)
                for candidate in sorted(root.glob(f"finetuned={profile}__src=*__rev=*")):
                    if candidate.is_dir():
                        add(candidate.name)
                for candidate in sorted(root.glob(f"finetuned={profile}__src=*__rev=*__qcache=v2")):
                    if candidate.is_dir():
                        add(candidate.name)
                for candidate in sorted(root.glob(f"finetuned={profile}__src=*__rev=*__qcache=v1")):
                    if candidate.is_dir():
                        add(candidate.name)

        for collection_variant in self._encoder_cache_variants_for_lookup():
            if "__rev=" not in collection_variant:
                continue
            add(f"{collection_variant}__qcache=v2")
            add(collection_variant)

        return variants

    def _available_finetuned_dirs(self) -> List[str]:
        available = []
        for root in self._candidate_adapter_roots():
            if not root.exists():
                continue
            for child in sorted(root.iterdir()):
                if child.is_dir() and child.name.startswith("finetuned_") and any(child.iterdir()):
                    display_name = child.name
                    namespace = child.parent.parent.name if len(child.parents) >= 2 else ""
                    if namespace and namespace != self.fine_tuning_source_namespace:
                        display_name = f"{namespace}/{child.name}"
                    if display_name not in available:
                        available.append(display_name)
        return available

    def _extract_adapter_archive(self, archive_path: Path, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path, "r") as zip_ref:
            zip_ref.extractall(output_dir)
        archive_path.unlink()
        print(f"Extracted adapter archive to {output_dir}")

    @staticmethod
    def _promote_cache_to_namespaced_path(source_path: Path, target_path: Path) -> None:
        if not source_path.exists() or target_path.exists():
            return
        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, target_path)
            print(f"Migrated legacy cache to: {target_path}")
        except Exception as exc:
            print(f"Failed to migrate legacy cache from {source_path} to {target_path}: {exc}")

    def calculate_similarities_batch(self, queries: List[str], target_ids: List[str], dataset: str = "train") -> List[
        float]:
        if self.document_model is None or self.embeddings is None:
            return [0.0] * len(queries)

        query_embeddings = self.encode_queries_batch(queries, dataset)

        doc_id_to_idx = {doc_id: idx for idx, doc_id in enumerate(self.collection_ids)}

        similarities = []
        for i, target_id in enumerate(target_ids):
            target_idx = doc_id_to_idx.get(target_id)
            if target_idx is not None:
                sim = float(np.dot(self.embeddings[target_idx], query_embeddings[i]))
                similarities.append(sim)
            else:
                similarities.append(0.0)

        return similarities

    def adapter_exists(self):
        if not self.fine_tune:
            return True
        if self.is_dual_encoder:
            return False
        local_full_dir = self._resolve_local_full_finetuned_dir()
        if local_full_dir is not None:
            return True
        model_safe = self.model_name.replace('/', '_')
        artifact_prefix = "model" if self.fine_tune_method == "full" else "adapter"
        for candidate_dir in self._candidate_adapter_dirs():
            adapter_zip_path = candidate_dir / f"{artifact_prefix}_{model_safe}_{candidate_dir.name.replace('finetuned_', '')}.zip"
            if self.fine_tune_method == "full":
                full_model_exists = (candidate_dir / "config.json").exists() and (
                    (candidate_dir / "model.safetensors").exists() or (candidate_dir / "pytorch_model.bin").exists()
                )
                if full_model_exists or adapter_zip_path.exists():
                    return True
            elif any(candidate_dir.glob("adapter_model.*")) or (candidate_dir / "adapter_config.json").exists() or adapter_zip_path.exists():
                return True
        return False

    def _get_collection_cache_path(self) -> Path:
        return self.collection_cache_dir / "collection_embeddings.pkl.gz"

    def _get_namespaced_collection_cache_candidates(self) -> List[Path]:
        candidates = []
        for cache_base in semantic_namespaced_cache_dataset_dirs(self.config):
            for encoder_variant in self._encoder_cache_variants_for_lookup():
                candidate = (
                    cache_base
                    / Path(*semantic_collection_namespace_parts(self.config))
                    / encoder_variant
                    / self.cache_model_id
                    / "collection_embeddings.pkl.gz"
                )
                if candidate not in candidates:
                    candidates.append(candidate)
            for candidate in self._get_revision_compatible_source_collection_cache_candidates(cache_base):
                if candidate not in candidates:
                    candidates.append(candidate)
        return candidates

    def _is_cache_compatible_with_current_model(self, cache_path: Path) -> bool:
        if not cache_path.exists():
            return False
        if not getattr(self, "cache_reference_mtime", 0.0):
            return True
        try:
            return cache_path.stat().st_mtime >= self.cache_reference_mtime
        except OSError:
            return False

    def _get_revision_compatible_source_collection_cache_candidates(self, cache_base: Path) -> List[Path]:
        if not getattr(self, "cache_revision", ""):
            return []
        source_tag = cache_slug(self.fine_tuning_source_namespace)
        candidates = []
        for profile in resolve_fine_tune_profile_aliases(self.model_cfg):
            candidate = (
                cache_base
                / Path(*semantic_collection_namespace_parts(self.config))
                / f"finetuned={profile}__src={source_tag}"
                / self.cache_model_id
                / "collection_embeddings.pkl.gz"
            )
            if self._is_cache_compatible_with_current_model(candidate):
                candidates.append(candidate)
        return candidates

    def _get_legacy_collection_cache_candidates(self) -> List[Path]:
        if getattr(self, "cache_revision", ""):
            return []
        current_namespace = resolve_collection_cache_namespace(
            self.config.get('data', {}).get('dataset_profile', 'sciwebdisc')
        )
        candidates = []
        profile_aliases = resolve_fine_tune_profile_aliases(self.model_cfg) if self.fine_tune else [self.fine_tune_profile]
        for cache_root in semantic_legacy_cache_dataset_dirs(self.config):
            namespace = cache_root.parent.name
            for profile in profile_aliases:
                suffix = legacy_semantic_collection_suffix(self.config, self.fine_tune, profile)
                legacy_path = (
                    cache_root.parent
                    / legacy_semantic_fields_dir(self.config)
                    / suffix
                    / self.cache_model_id
                    / "collection_embeddings.pkl.gz"
                )
                if namespace == current_namespace:
                    candidates.insert(0, legacy_path)
                elif legacy_path not in candidates:
                    candidates.append(legacy_path)
        return candidates

    def _get_query_cache_dir(self, dataset: str) -> Path:
        cache_dir = self.query_cache_root / Path(*semantic_query_namespace_parts(self.config, dataset))
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    def _get_queries_cache_path(self, dataset: str) -> Path:
        return self._get_query_cache_dir(dataset) / "queries_embeddings.pkl.gz"

    def _get_namespaced_queries_cache_candidates(self, dataset: str) -> List[Path]:
        candidates = []
        query_roots = semantic_query_namespaced_cache_dataset_dirs(self.config)
        field_roots = semantic_field_bound_query_namespaced_cache_dataset_dirs(self.config)
        prefer_current_field_bound = len(query_roots) > 1
        # Back-compat: older runs did not encode query translation into the cache namespace.
        # If translation is enabled for this split now, we try the "no-translation" namespace too so we can
        # promote the old cache into the new, more specific directory.
        query_preproc = self.config.get("preprocessing", {}).get("query_preprocessing", {})
        translation_cfg = query_preproc.get("translation", {})
        translation_enabled = bool(translation_cfg.get("enabled", False))
        translation_apply_splits = {
            normalize_dataset_split(item)
            for item in translation_cfg.get("apply_splits", ["dev"])
        }
        try_legacy_translationless = translation_enabled and normalize_dataset_split(dataset) in translation_apply_splits

        def add_candidate(candidate: Path) -> None:
            if candidate not in candidates:
                candidates.append(candidate)

        def candidate_for_root(cache_base: Path, encoder_variant: str, *, include_translation: bool) -> Path:
            return (
                cache_base
                / encoder_variant
                / self.cache_model_id
                / Path(
                    *semantic_query_namespace_parts(
                        self.config,
                        dataset,
                        include_translation=include_translation,
                    )
                )
                / "queries_embeddings.pkl.gz"
            )

        for index, query_root in enumerate(query_roots):
            field_root = field_roots[index] if index < len(field_roots) else None
            prioritize_field_bound = prefer_current_field_bound and index == 0
            for encoder_variant in self._query_cache_variants_for_lookup():
                if prioritize_field_bound and field_root is not None:
                    add_candidate(candidate_for_root(field_root, encoder_variant, include_translation=True))
                    if try_legacy_translationless:
                        add_candidate(candidate_for_root(field_root, encoder_variant, include_translation=False))
                add_candidate(candidate_for_root(query_root, encoder_variant, include_translation=True))
                if try_legacy_translationless:
                    add_candidate(candidate_for_root(query_root, encoder_variant, include_translation=False))
                if not prioritize_field_bound and field_root is not None:
                    add_candidate(candidate_for_root(field_root, encoder_variant, include_translation=True))
                    if try_legacy_translationless:
                        add_candidate(candidate_for_root(field_root, encoder_variant, include_translation=False))

            namespace_root = query_root.parent
            if not namespace_root.exists():
                continue
            try:
                field_dirs = sorted(
                    child for child in namespace_root.iterdir()
                    if child.is_dir() and child.name.startswith("fields=")
                )
            except OSError:
                field_dirs = []
            for field_dir in field_dirs:
                if field_root is not None and field_dir == field_root:
                    continue
                for encoder_variant in self._query_cache_variants_for_lookup():
                    add_candidate(candidate_for_root(field_dir, encoder_variant, include_translation=True))
                    if try_legacy_translationless:
                        add_candidate(candidate_for_root(field_dir, encoder_variant, include_translation=False))
            for candidate in self._get_revision_compatible_source_query_cache_candidates(
                query_root,
                dataset,
                include_translation=True,
            ):
                add_candidate(candidate)
            if try_legacy_translationless:
                for candidate in self._get_revision_compatible_source_query_cache_candidates(
                    query_root,
                    dataset,
                    include_translation=False,
                ):
                    add_candidate(candidate)
            if field_root is not None:
                for candidate in self._get_revision_compatible_source_query_cache_candidates(
                    field_root,
                    dataset,
                    include_translation=True,
                ):
                    add_candidate(candidate)
                if try_legacy_translationless:
                    for candidate in self._get_revision_compatible_source_query_cache_candidates(
                        field_root,
                        dataset,
                        include_translation=False,
                    ):
                        add_candidate(candidate)
        return candidates

    def _get_revision_compatible_source_query_cache_candidates(
        self,
        cache_base: Path,
        dataset: str,
        *,
        include_translation: bool,
    ) -> List[Path]:
        if not getattr(self, "cache_revision", ""):
            return []
        source_tag = cache_slug(self.fine_tuning_source_namespace)
        candidates = []
        for profile in resolve_fine_tune_profile_aliases(self.model_cfg):
            variants = [
                f"finetuned={profile}__src={source_tag}__qcache=v2",
                f"finetuned={profile}__src={source_tag}",
                f"finetuned={profile}__src={source_tag}__qcache=v1",
            ]
            for variant in variants:
                candidate = (
                    cache_base
                    / variant
                    / self.cache_model_id
                    / Path(
                        *semantic_query_namespace_parts(
                            self.config,
                            dataset,
                            include_translation=include_translation,
                        )
                    )
                    / "queries_embeddings.pkl.gz"
                )
                if self._is_cache_compatible_with_current_model(candidate):
                    candidates.append(candidate)
        return candidates

    @staticmethod
    def _cache_namespace_name(path: Path) -> str:
        parts = path.parts
        try:
            embeddings_idx = parts.index("embeddings")
        except ValueError:
            return ""
        namespace_idx = embeddings_idx + 1
        if namespace_idx >= len(parts):
            return ""
        return str(parts[namespace_idx])

    def _get_legacy_queries_cache_candidates(self, dataset: str) -> List[Path]:
        if getattr(self, "cache_revision", ""):
            return []
        if self.query_cache_variant != self.encoder_cache_variant:
            return []
        chunking_suffix = "_chunked" if self.chunking_enabled else ""
        overlap_suffix = f"_fixed{self.overlap_size}" if self.chunking_enabled else ""
        file_suffix = f"{chunking_suffix}{overlap_suffix}".strip("_")
        file_suffix = "_" + file_suffix if file_suffix else ""
        current_namespace = resolve_dataset_cache_namespace(
            self.config.get('data', {}).get('dataset_profile', 'sciwebdisc')
        )
        candidates = []
        profile_aliases = resolve_fine_tune_profile_aliases(self.model_cfg) if self.fine_tune else [self.fine_tune_profile]
        for cache_root in semantic_legacy_cache_dataset_dirs(self.config):
            namespace = cache_root.parent.name
            if namespace != current_namespace:
                continue
            for profile in profile_aliases:
                for suffix in legacy_semantic_query_suffixes(self.config, self.fine_tune, profile):
                    legacy_path = (
                        cache_root.parent
                        / legacy_semantic_fields_dir(self.config)
                        / suffix
                        / self.cache_model_id
                        / f"queries_{dataset}_embeddings{file_suffix}.pkl.gz"
                    )
                    if legacy_path not in candidates:
                        candidates.append(legacy_path)
        return candidates

    def _load_collection_embeddings_from_cache(self) -> bool:
        cache_path = self._get_collection_cache_path()
        namespaced_candidates = self._get_namespaced_collection_cache_candidates()
        legacy_candidates = self._get_legacy_collection_cache_candidates()
        selected_path = next((path for path in namespaced_candidates if path.exists()), None)
        if selected_path is None:
            selected_path = next((path for path in legacy_candidates if path.exists()), None)
        if selected_path is None:
            print(f"No cached embeddings found at: {cache_path}")
            return False
        if selected_path.exists():
            try:
                with gzip.open(selected_path, 'rb') as f:
                    cached_data = pickle.load(f)
                    self.embeddings = cached_data['embeddings']
                    self.collection_ids = [str(doc_id) for doc_id in cached_data['collection_ids']]
                    if selected_path != cache_path:
                        self._promote_cache_to_namespaced_path(selected_path, cache_path)
                    print(f"Loaded cached embeddings from: {selected_path}")
                    return True
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load collection cache from {selected_path}. "
                    "The cache is likely incompatible with the current local Python/numpy environment. "
                    "Delete/regenerate the cache or align the environment before rerunning."
                ) from e
        print(f"No cached embeddings found at: {cache_path}")
        return False

    def _save_collection_embeddings_to_cache(self):
        if self.embeddings is None:
            return
        cache_path = self._get_collection_cache_path()
        cached_data = {
            'embeddings': self.embeddings,
            'collection_ids': self.collection_ids,
            'model_name': self.model_name
        }
        try:
            self._atomic_write_gzip_pickle(cache_path, cached_data)
            print(f"Saved embeddings cache to: {cache_path}")
        except Exception as e:
            print(f"Failed to save cache to {cache_path}: {e}")

    CACHE_QUERY_SPACE_RE = re.compile(r"\s+")

    def _normalize_cache_query_key(self, query: str) -> str:
        text = unicodedata.normalize('NFKC', str(query or '')).strip().lower()
        return self.CACHE_QUERY_SPACE_RE.sub(' ', text)

    def set_dataset(self, dataset: str):
        if self.current_dataset == dataset:
            return
        self._save_queries_embeddings_to_cache()
        self.current_dataset = dataset
        self.query_embeddings_cache = {}
        self.query_embeddings_cache_normalized = {}
        self.queries_cache_loaded = False
        self.queries_cache_modified = False

    def _load_queries_embeddings_from_cache(self):
        if self.queries_cache_loaded or not self.current_dataset:
            return
        cache_path = self._get_queries_cache_path(self.current_dataset)
        namespaced_candidates = self._get_namespaced_queries_cache_candidates(self.current_dataset)
        legacy_candidates = self._get_legacy_queries_cache_candidates(self.current_dataset)
        selected_path = next((path for path in namespaced_candidates if path.exists()), None)
        if selected_path is None:
            selected_path = next((path for path in legacy_candidates if path.exists()), None)
        if selected_path is not None and selected_path.exists():
            try:
                with gzip.open(selected_path, 'rb') as f:
                    self.query_embeddings_cache = pickle.load(f)
                source_namespace = self._cache_namespace_name(selected_path)
                target_namespace = self._cache_namespace_name(cache_path)
                same_namespace = bool(source_namespace) and source_namespace == target_namespace
                if selected_path != cache_path and same_namespace:
                    self._promote_cache_to_namespaced_path(selected_path, cache_path)
                print(
                    f"Loaded query-embedding cache file with {len(self.query_embeddings_cache)} entries from: {selected_path}"
                )
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load query cache from {selected_path}. "
                    "The cache is likely corrupted or incompatible with the current local Python/numpy environment. "
                    "Delete/regenerate the cache or align the environment before rerunning."
                ) from e
        self.query_embeddings_cache_normalized = {
            self._normalize_cache_query_key(key): value
            for key, value in self.query_embeddings_cache.items()
        }
        self.queries_cache_loaded = True

    @staticmethod
    def _atomic_write_gzip_pickle(cache_path: Path, payload: Any) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(cache_path.name + ".tmp")
        with gzip.open(tmp_path, 'wb') as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cache_path)

    def _save_queries_embeddings_to_cache(self):
        if not self.queries_cache_modified or not self.current_dataset:
            return
        cache_path = self._get_queries_cache_path(self.current_dataset)
        try:
            self._atomic_write_gzip_pickle(cache_path, self.query_embeddings_cache)
            self.queries_cache_modified = False
        except Exception as e:
            print(f"Failed to save query cache to {cache_path}: {e}")

    def get_cached_query_embedding(self, query: str, dataset: str = 'test'):
        if self.current_dataset != dataset:
            self.set_dataset(dataset)
        self._load_queries_embeddings_from_cache()
        embedding = self.query_embeddings_cache.get(query)
        if embedding is not None:
            return embedding
        normalized_query = self._normalize_cache_query_key(query)
        embedding = self.query_embeddings_cache_normalized.get(normalized_query)
        return embedding

    def initialize_model(self):
        if self.document_model is not None and self.query_model is not None:
            return
        model_safe = self.model_name.replace('/', '_')
        artifact_prefix = "model" if self.fine_tune_method == "full" else "adapter"
        resolved_adapter_dir = self._resolve_existing_adapter_dir()
        resolved_profile = resolved_adapter_dir.name.replace("finetuned_", "")
        zip_path = resolved_adapter_dir / f"{artifact_prefix}_{model_safe}_{resolved_profile}.zip"
        local_full_dir = self._resolve_local_full_finetuned_dir()

        if self.is_dual_encoder and self.fine_tune:
            raise ValueError(
                f"fine_tune is not supported for dual encoder model '{self.model_name}'. "
                "Set fine_tune: false or use single-encoder mode."
            )
        if self.use_remote_adapter and self.fine_tune:
            raise ValueError(
                f"Model '{self.model_name}' cannot use both fine_tune=true and use_remote_adapter=true."
            )

        if self.fine_tune and not self.adapter_exists():
            available = self._available_finetuned_dirs()
            available_msg = f" Available non-empty artifacts: {', '.join(available)}." if available else ""
            raise FileNotFoundError(
                f"fine_tune is enabled for {self.model_name}, but no fine-tuning artifact was found. "
                f"Expected adapter/model files or archive under {self.adapter_root}. "
                f"Requested profile={self.fine_tune_profile}.{available_msg} "
                f"Set fine_tune: false for this model or place the artifact and rerun."
            )

        if self.fine_tune and local_full_dir is None:
            if zip_path.exists():
                self._extract_adapter_archive(zip_path, resolved_adapter_dir)
        if self.fine_tune and self.fine_tune_method == "full":
            if local_full_dir is not None:
                self.document_model = SentenceTransformer(str(local_full_dir), trust_remote_code=True)
            elif (resolved_adapter_dir / "config.json").exists():
                self.document_model = SentenceTransformer(str(resolved_adapter_dir), trust_remote_code=True)
            else:
                self.document_model = self._load_sentence_transformer_with_guidance(self.document_model_name)
        else:
            self.document_model = self._load_sentence_transformer_with_guidance(self.document_model_name)
        if self.is_dual_encoder:
            if self.query_model_name == self.document_model_name:
                self.query_model = self.document_model
            else:
                self.query_model = self._load_sentence_transformer_with_guidance(self.query_model_name)
        else:
            self.query_model = self.document_model
        self.model = self.document_model
        if self.use_remote_adapter:
            self._apply_configured_remote_adapters()
        if self.max_seq_length:
            self.document_model.max_seq_length = int(self.max_seq_length)
            if hasattr(self.document_model, "tokenizer") and self.document_model.tokenizer is not None:
                self.document_model.tokenizer.model_max_length = int(self.max_seq_length)
            if self.query_model is not self.document_model:
                self.query_model.max_seq_length = int(self.max_seq_length)
                if hasattr(self.query_model, "tokenizer") and self.query_model.tokenizer is not None:
                    self.query_model.tokenizer.model_max_length = int(self.max_seq_length)
            print(f"Using max_seq_length={self.document_model.max_seq_length} for {self.model_name}")
        if self.chunking_enabled:
            self.document_tokenizer = self.document_model.tokenizer
            self.query_tokenizer = self.query_model.tokenizer if self.query_model is not None else None
            self.tokenizer = self.document_tokenizer
        if self.fine_tune and self.fine_tune_method == "adapter" and self.adapter_exists():
            adapter_dir = resolved_adapter_dir
            try:
                from peft import PeftModel
                from transformers import AutoModel
                # Respect local_model_path for offline-friendly adapter loading.
                base_id = self.model_name
                if self.local_model_path:
                    candidate = Path(str(self.local_model_path))
                    if candidate.exists():
                        base_id = str(candidate)
                base_model = AutoModel.from_pretrained(base_id, trust_remote_code=True)
                self.document_model._first_module().auto_model = PeftModel.from_pretrained(base_model, adapter_dir)
                print(f"Loaded adapter from {adapter_dir}")
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load adapter from {adapter_dir} for model {self.model_name}: {e}"
                ) from e

        # Ensure the final model weights (including any adapters) are on the intended device.
        self._maybe_move_models_to_device()

    def _maybe_move_models_to_device(self) -> None:
        raw = str(self.device or "").strip()
        device = raw.lower() if raw else "auto"
        if device == "auto":
            try:
                import torch  # type: ignore

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        try:
            if self.document_model is not None:
                self.document_model.to(device)
            if self.query_model is not None and self.query_model is not self.document_model:
                self.query_model.to(device)
            if device != "cpu":
                print(f"Using device={device} for {self.model_name}")
        except Exception as e:
            print(f"Failed to move {self.model_name} to device={device}; falling back to CPU. Error: {e}")
            if self.document_model is not None:
                self.document_model.to("cpu")
            if self.query_model is not None and self.query_model is not self.document_model:
                self.query_model.to("cpu")

    def _apply_remote_peft_adapter(
        self,
        sentence_model: SentenceTransformer,
        adapter_model_name: str,
        base_model_name: str
    ) -> None:
        try:
            from peft import PeftModel
            from transformers import AutoModel
            base_model = AutoModel.from_pretrained(base_model_name, trust_remote_code=True)
            sentence_model._first_module().auto_model = PeftModel.from_pretrained(base_model, adapter_model_name)
            print(f"Loaded remote adapter {adapter_model_name} on base {base_model_name}")
        except Exception as e:
            if isinstance(e, KeyError) and str(e).strip("'") == "peft_type":
                raise RuntimeError(
                    f"Remote adapter '{adapter_model_name}' is not PEFT-compatible (missing 'peft_type'). "
                    "This pipeline currently supports PEFT adapters only. "
                    "Use the base model directly or provide a PEFT-format adapter."
                ) from e
            raise RuntimeError(
                f"Failed to load remote adapter '{adapter_model_name}' on base '{base_model_name}' "
                f"for model '{self.model_name}': {e}"
            ) from e

    def _apply_configured_remote_adapters(self) -> None:
        if not self.remote_adapter_model_name:
            raise ValueError(
                f"Model '{self.model_name}' has use_remote_adapter=true but remote_adapter_model_name is missing."
            )
        document_base = self.remote_adapter_base_model_name or self.document_model_name
        self._apply_remote_peft_adapter(self.document_model, self.remote_adapter_model_name, document_base)

        if self.query_model is self.document_model:
            return

        query_adapter = self.query_remote_adapter_model_name or self.remote_adapter_model_name
        query_base = self.query_remote_adapter_base_model_name or self.query_model_name
        self._apply_remote_peft_adapter(self.query_model, query_adapter, query_base)

    def _load_sentence_transformer_with_guidance(self, model_id: str) -> SentenceTransformer:
        try:
            local_source = None
            if self.local_model_path:
                candidate = Path(str(self.local_model_path))
                if candidate.exists():
                    local_source = str(candidate)
            model_id = local_source or model_id
            load_kwargs = {"trust_remote_code": True}
            if "Qwen/Qwen3-Embedding-8B" in str(model_id):
                load_kwargs["model_kwargs"] = {
                    "low_cpu_mem_usage": True,
                    "torch_dtype": "auto",
                }
            return SentenceTransformer(model_id, **load_kwargs)
        except TypeError as e:
            msg = str(e)
            if "peft_type" in msg or "PeftConfig" in msg:
                raise ValueError(
                    f"Model '{model_id}' could not be loaded as a SentenceTransformer because it appears to be an "
                    "adapter-only/PEFT repo. Use a base encoder checkpoint instead "
                    "(e.g. 'allenai/specter2_base' instead of 'allenai/specter2')."
                ) from e
            raise

    def _encode_with_adaptive_batch(
        self,
        encoder: SentenceTransformer,
        texts: List[str],
        show_progress_bar: bool = False
    ) -> np.ndarray:
        batch_size = max(1, int(self.encode_batch_size))
        min_batch_size = max(1, int(self.min_encode_batch_size))
        while True:
            try:
                return encoder.encode(
                    texts,
                    show_progress_bar=show_progress_bar,
                    batch_size=batch_size,
                    normalize_embeddings=True
                )
            except RuntimeError as e:
                error_msg = str(e).lower()
                is_memory_error = "out of memory" in error_msg or "not enough memory" in error_msg
                if not is_memory_error or batch_size <= min_batch_size:
                    raise
                new_batch_size = max(min_batch_size, batch_size // 2)
                if new_batch_size == batch_size:
                    raise
                print(
                    f"Embedding memory error at batch_size={batch_size}; "
                    f"retrying with batch_size={new_batch_size}"
                )
                batch_size = new_batch_size

    def _get_adjusted_chunk_size(self, tokenizer):
        max_length = tokenizer.model_max_length
        paper_chunk_size = max_length - 50
        paper_overlap = self.overlap_size
        if max_length >= paper_chunk_size + 10:
            return paper_chunk_size, paper_overlap
        scale_factor = (max_length - 10) / paper_chunk_size
        adjusted_chunk_size = int(paper_chunk_size * scale_factor)
        adjusted_overlap = int(paper_overlap * scale_factor)
        return max(100, adjusted_chunk_size), max(10, adjusted_overlap)

    def _chunk_text(self, text: str, tokenizer) -> List[str]:
        if not tokenizer or not self.chunking_enabled:
            return [text]
        test_tokens = tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            verbose=False,
        )["input_ids"]
        max_model_length = tokenizer.model_max_length
        if len(test_tokens) <= max_model_length:
            return [text]
        tokens = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False,
        )["input_ids"]
        chunk_size, overlap = self._get_adjusted_chunk_size(tokenizer)
        chunks = []
        for i in range(0, len(tokens), chunk_size - overlap):
            end_idx = min(i + chunk_size, len(tokens))
            chunk_tokens = tokens[i:end_idx]
            chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            chunks.append(chunk_text)
            if end_idx >= len(tokens):
                break
        return chunks

    def _encode_chunked_text(self, encoder: SentenceTransformer, tokenizer, text: str) -> np.ndarray:
        chunks = self._chunk_text(text, tokenizer)
        if len(chunks) == 1:
            return self._encode_with_adaptive_batch(encoder, [chunks[0]])[0]
        valid_chunks = []
        for chunk in chunks:
            tokens = tokenizer.encode(chunk, add_special_tokens=True)
            if len(tokens) <= tokenizer.model_max_length:
                valid_chunks.append(chunk)
        if not valid_chunks:
            return np.zeros(encoder.get_sentence_embedding_dimension())
        chunk_embeddings = self._encode_with_adaptive_batch(encoder, valid_chunks)
        mean_pool = np.mean(chunk_embeddings[1:], axis=0) if len(chunk_embeddings) > 1 else np.zeros_like(
            chunk_embeddings[0])
        first_chunk_weight = 0.6
        other_pool_weight = 0.4
        combined_embedding = first_chunk_weight * chunk_embeddings[0] + other_pool_weight * mean_pool
        norm = np.linalg.norm(combined_embedding)
        if norm > 0:
            combined_embedding = combined_embedding / norm
        return combined_embedding

    def _encode_collection_with_chunking(self, texts: List[str]) -> np.ndarray:
        total_docs = len(texts)
        embeddings = []
        start_time = time.time()
        long_doc_count = 0
        total_chunks = 0
        progress_every = max(25, min(250, total_docs // 10 or 25))

        print(
            f"Chunked collection encoding enabled for {self.model_name}: "
            f"{total_docs} docs, overlap={self.overlap_size}, max_seq_length={self.max_seq_length or 'model_default'}"
        )

        for index, text in enumerate(texts, start=1):
            chunks = self._chunk_text(text, self.document_tokenizer)
            total_chunks += len(chunks)
            if len(chunks) > 1:
                long_doc_count += 1
            embeddings.append(self._encode_chunked_text(self.document_model, self.document_tokenizer, text))

            if index == 1 or index % progress_every == 0 or index == total_docs:
                elapsed = time.time() - start_time
                docs_per_sec = index / elapsed if elapsed > 0 else 0.0
                avg_chunks = total_chunks / index if index else 0.0
                print(
                    f"Collection embedding progress for {self.model_name}: "
                    f"{index}/{total_docs} docs "
                    f"({docs_per_sec:.2f} docs/s, avg_chunks={avg_chunks:.2f}, long_docs={long_doc_count})"
                )

        return np.array(embeddings)

    def _encode_queries_with_chunking(self, queries: List[str], dataset: str) -> np.ndarray:
        """
        Chunking-aware query encoding.

        Important behavior: for the common case where queries fit within the model's max length
        (avg_chunks=1), we still encode them as a *single batch* instead of calling the model once
        per query. Only truly long queries fall back to chunked pooling.
        """
        total_queries = len(queries)
        if total_queries == 0:
            return np.array([])

        start_time = time.time()
        embeddings_by_index: list[np.ndarray | None] = [None for _ in range(total_queries)]
        short_texts: list[str] = []
        short_indices: list[int] = []
        long_items: list[tuple[int, str]] = []
        total_chunks = 0

        for i, query in enumerate(queries):
            chunks = self._chunk_text(query, self.query_tokenizer)
            total_chunks += len(chunks)
            if len(chunks) <= 1:
                short_indices.append(i)
                short_texts.append(query)
            else:
                long_items.append((i, query))

        long_query_count = len(long_items)

        # Fast path: batch encode all short queries together.
        if short_texts:
            short_embeddings = self._encode_with_adaptive_batch(self.query_model, short_texts, show_progress_bar=False)
            for idx, emb in zip(short_indices, short_embeddings):
                embeddings_by_index[idx] = emb

        # Slow path: only for rare long queries, chunk and pool per query.
        # (We can batch chunks too, but this keeps complexity down and avoids memory spikes.)
        if long_items:
            for idx, query in long_items:
                embeddings_by_index[idx] = self._encode_chunked_text(self.query_model, self.query_tokenizer, query)

        elapsed = time.time() - start_time
        queries_per_sec = total_queries / elapsed if elapsed > 0 else 0.0
        avg_chunks = total_chunks / total_queries if total_queries else 0.0
        print(
            f"Query embedding progress for {self.model_name} [{dataset}]: "
            f"{total_queries}/{total_queries} queries "
            f"({queries_per_sec:.2f} q/s, avg_chunks={avg_chunks:.2f}, long_queries={long_query_count})"
        )

        if any(emb is None for emb in embeddings_by_index):
            raise RuntimeError("Internal error: missing query embedding(s) after chunked encoding.")
        return np.array(embeddings_by_index)

    def set_collection(self, collection: Any):
        if self._load_collection_embeddings_from_cache():
            return
        if self.document_model is None:
            self.initialize_model()
        print(f"Encoding collection embeddings for {len(collection)} documents...")
        texts = [paper['processed_text'] for paper in collection]
        if self.chunking_enabled:
            self.embeddings = self._encode_collection_with_chunking(texts)
        else:
            self.embeddings = self._encode_with_adaptive_batch(
                self.document_model,
                texts,
                show_progress_bar=True
            )
        self.collection_ids = [str(paper['cord_uid']) for paper in collection]
        self._save_collection_embeddings_to_cache()

    def flush_query_embeddings_cache(self) -> None:
        self._save_queries_embeddings_to_cache()

    def encode_queries_batch(
        self,
        queries: List[str],
        dataset: str = "test",
        *,
        flush_cache: bool = True,
    ) -> np.ndarray:
        if self.current_dataset != dataset:
            self.set_dataset(dataset)
        self._load_queries_embeddings_from_cache()
        uncached_queries = []
        uncached_indices = []
        embeddings_by_index = {}
        for i, query in enumerate(queries):
            cached_embedding = self.get_cached_query_embedding(query, dataset=dataset)
            if cached_embedding is None:
                uncached_queries.append(query)
                uncached_indices.append(i)
                continue
            embeddings_by_index[i] = cached_embedding
            if query not in self.query_embeddings_cache:
                self.query_embeddings_cache[query] = cached_embedding
                self.query_embeddings_cache_normalized[self._normalize_cache_query_key(query)] = cached_embedding
                self.queries_cache_modified = True
        if uncached_queries:
            if self.query_model is None:
                self.initialize_model()
            cached_count = len(queries) - len(uncached_queries)
            print(
                f"Encoding {len(uncached_queries)} uncached queries for split '{dataset}' "
                f"({cached_count} served from cache; exact text match to current queries)..."
            )
            if self.chunking_enabled:
                new_embeddings = self._encode_queries_with_chunking(uncached_queries, dataset)
            else:
                new_embeddings = self._encode_with_adaptive_batch(self.query_model, uncached_queries)
            for query, index, embedding in zip(uncached_queries, uncached_indices, new_embeddings):
                self.query_embeddings_cache[query] = embedding
                self.query_embeddings_cache_normalized[self._normalize_cache_query_key(query)] = embedding
                embeddings_by_index[index] = embedding
                self.queries_cache_modified = True

        all_embeddings = [embeddings_by_index[i] for i in range(len(queries))]

        if flush_cache:
            self._save_queries_embeddings_to_cache()
        return np.array(all_embeddings)

    def encode_query(self, query: str, dataset: str = "test") -> np.ndarray:
        return self.encode_queries_batch([query], dataset)[0]

    def retrieve(self, query: str, collection: Any, dataset: str = "test") -> List[str]:
        if self.document_model is None or self.embeddings is None:
            self.set_collection(collection)
        query_embedding = self.encode_query(query, dataset)
        if query_embedding.ndim == 2:
            query_embedding = query_embedding.flatten()
        similarities = np.dot(self.embeddings, query_embedding)
        top_k = self.get_candidate_top_k()
        if top_k <= 0:
            return []
        top_indices = similarities.argsort()[-top_k:][::-1]
        return [self.collection_ids[i] for i in top_indices]

    def calculate_similarity(self, query: str, collection: Any, target_paper_id: str, dataset: str = "test") -> float:
        if self.document_model is None or self.embeddings is None:
            self.set_collection(collection)
        query_embedding = self.encode_query(query, dataset)
        if query_embedding.ndim == 2:
            query_embedding = query_embedding.flatten()
        target_index = self.collection_ids.index(str(target_paper_id))
        target_embedding = self.embeddings[target_index]
        return float(np.dot(target_embedding, query_embedding))

    def process(self, query: str, collection: Any, dataset: str = "test") -> Optional[List[str]]:
        if self.document_model is None or self.embeddings is None:
            self.set_collection(collection)
        results = self.retrieve(query, collection, dataset=dataset)
        if hasattr(self, 'threshold') and self.threshold is not None and results:
            max_score = self.calculate_similarity(query, collection, results[0], dataset=dataset) if results else 0.0
            if max_score >= self.threshold:
                return results
            return None
        return results

    def process_without_threshold(self, query: str, collection: Any, dataset: str = "test") -> Optional[List[str]]:
        if self.document_model is None or self.embeddings is None:
            self.set_collection(collection)
        return self.retrieve(query, collection, dataset=dataset)

    def process_queries_batch(
        self,
        queries: Dict[str, str],
        collection: Any,
        dataset: str = "test",
    ) -> Dict[str, List[str]]:
        if not queries:
            return {}
        if self.document_model is None or self.embeddings is None:
            self.set_collection(collection)

        query_ids = list(queries.keys())
        query_texts = [queries[query_id] for query_id in query_ids]
        print(
            f"Running semantic batch retrieval for {len(query_ids)} queries against "
            f"{len(self.collection_ids)} cached document embeddings..."
        )
        query_embeddings = self.encode_queries_batch(query_texts, dataset=dataset)

        similarities = np.matmul(query_embeddings, self.embeddings.T)
        top_k = self.get_candidate_top_k()
        if top_k <= 0:
            return {query_id: [] for query_id in query_ids}

        candidate_idx = np.argpartition(similarities, -top_k, axis=1)[:, -top_k:]
        candidate_scores = np.take_along_axis(similarities, candidate_idx, axis=1)
        sorted_order = np.argsort(candidate_scores, axis=1)[:, ::-1]
        top_indices = np.take_along_axis(candidate_idx, sorted_order, axis=1)
        top_scores = np.take_along_axis(candidate_scores, sorted_order, axis=1)[:, 0]

        self._last_batch_top_scores = {
            query_id: float(score)
            for query_id, score in zip(query_ids, top_scores)
        }
        print(f"Finished semantic batch retrieval for {len(query_ids)} queries.")

        return {
            query_id: [self.collection_ids[idx] for idx in row]
            for query_id, row in zip(query_ids, top_indices)
        }
