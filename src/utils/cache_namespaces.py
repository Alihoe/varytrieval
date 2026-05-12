from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List
from src.config.config_loader import (
    resolve_collection_cache_namespace,
    resolve_collection_legacy_cache_namespaces,
    resolve_dataset_cache_namespace,
    resolve_dataset_legacy_cache_namespaces,
    resolve_query_preprocessing_labels,
    resolve_translation_label,
)


_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9._=-]+")


def cache_slug(value: Any) -> str:
    text = str(value or "").strip()
    return _NON_ALNUM_RE.sub("_", text) or "unknown"


def normalize_dataset_split(dataset: str | None) -> str:
    split = str(dataset or "adhoc").strip().lower()
    if split == "val":
        split = "dev"
    return split or "adhoc"


def semantic_fields_dir(config: Dict[str, Any]) -> str:
    fields = config.get("data_selection", {}).get("collection_fields", ["title", "abstract"])
    return f"fields={cache_slug('_'.join(fields))}"


def semantic_collection_namespace_parts(config: Dict[str, Any]) -> List[str]:
    preprocessing = config.get("preprocessing", {})
    parts: List[str] = ["collection_namespace"]

    summarization_cfg = preprocessing.get("summarization", {})
    if bool(summarization_cfg.get("enabled", False)):
        parts.extend(["summarization", f"sentences={int(summarization_cfg.get('sentences', 2))}"])
    elif bool(preprocessing.get("normalization", {}).get("enabled", False)):
        parts.append("normalize")
    else:
        parts.append("raw")

    chunking_cfg = config.get("retrieval_chunking", {})
    if bool(chunking_cfg.get("enabled", False)):
        parts.extend(["chunking", f"overlap={int(chunking_cfg.get('overlap_size', 100))}"])
    else:
        parts.extend(["chunking", "disabled"])

    return parts


def semantic_query_namespace_parts(
    config: Dict[str, Any],
    dataset: str | None,
    *,
    include_translation: bool = True,
) -> List[str]:
    split = normalize_dataset_split(dataset)
    query_preproc = config.get("preprocessing", {}).get("query_preprocessing", {})
    parts: List[str] = ["query_namespace", f"split={split}"]
    transforms: List[str] = []

    if bool(query_preproc.get("strip_tweet_artifacts", {}).get("enabled", False)):
        transforms.append("strip_tweet_artifacts")
    if bool(query_preproc.get("expand_contractions", {}).get("enabled", False)):
        transforms.append("expand_contractions")

    translation_cfg = query_preproc.get("translation", {})
    if include_translation and bool(translation_cfg.get("enabled", False)):
        apply_splits = {
            normalize_dataset_split(item)
            for item in translation_cfg.get("apply_splits", ["dev"])
        }
        if split in apply_splits:
            dataset_profile = str(config.get("data", {}).get("dataset_profile", "") or "").strip().lower()
            label = resolve_translation_label(translation_cfg, dataset_profile)
            if label:
                transforms.extend(["translation", label])

    emo_cfg = query_preproc.get("emotionality_rewrite", {})
    apply_splits = {
        normalize_dataset_split(item)
        for item in emo_cfg.get("apply_splits", ["dev", "test"])
    }
    if bool(emo_cfg.get("enabled", False)) and split in apply_splits:
        transforms.extend(
            [
                "emotionality_rewrite",
                f"detector={cache_slug(emo_cfg.get('detector_model', 'distilbert-base-uncased-finetuned-sst-2-english'))}",
                f"provider={cache_slug(emo_cfg.get('provider', 'ollama'))}",
                f"rewriter={cache_slug(emo_cfg.get('model', 'llama3.2:3b'))}",
                f"prompt={cache_slug(emo_cfg.get('prompt_version', 'v1'))}",
            ]
        )
        mode = str(emo_cfg.get("threshold_mode", "train_quantile")).strip().lower()
        transforms.append(f"threshold_mode={cache_slug(mode)}")
        if mode == "fixed":
            transforms.append(f"threshold_value={float(emo_cfg.get('threshold_value', 0.5)):.4f}")
        else:
            transforms.append(f"threshold_quantile={float(emo_cfg.get('threshold_quantile', 0.5)):.4f}")

    if bool(query_preproc.get("normalize", {}).get("enabled", False)):
        transforms.append("normalize_like_documents")

    if transforms:
        parts.extend(transforms)
    else:
        parts.append("raw")

    chunking_cfg = config.get("retrieval_chunking", {})
    if bool(chunking_cfg.get("enabled", False)):
        parts.extend(["chunking", f"overlap={int(chunking_cfg.get('overlap_size', 100))}"])
    else:
        parts.extend(["chunking", "disabled"])

    return parts


def semantic_cache_dataset_dir(config: Dict[str, Any]) -> Path:
    dataset_name = resolve_collection_cache_namespace(config.get("data", {}).get("dataset_profile", "sciwebdisc"))
    return Path("cache") / "embeddings" / dataset_name / semantic_fields_dir(config)


def semantic_query_cache_dataset_dir(config: Dict[str, Any]) -> Path:
    dataset_name = resolve_dataset_cache_namespace(config.get("data", {}).get("dataset_profile", "sciwebdisc"))
    return Path("cache") / "embeddings" / dataset_name / "query_cache"


def semantic_legacy_cache_dataset_dirs(config: Dict[str, Any]) -> List[Path]:
    dataset_profile = config.get("data", {}).get("dataset_profile", "sciwebdisc")
    namespaces = resolve_collection_legacy_cache_namespaces(dataset_profile)
    return [Path("cache") / "embeddings" / name / semantic_fields_dir(config) for name in namespaces]


def semantic_namespaced_cache_dataset_dirs(config: Dict[str, Any]) -> List[Path]:
    dataset_profile = config.get("data", {}).get("dataset_profile", "sciwebdisc")
    current_namespace = resolve_collection_cache_namespace(dataset_profile)
    namespaces = [current_namespace]
    for namespace in resolve_collection_legacy_cache_namespaces(dataset_profile):
        if namespace not in namespaces:
            namespaces.append(namespace)
    return [Path("cache") / "embeddings" / name / semantic_fields_dir(config) for name in namespaces]


def semantic_query_namespaced_cache_dataset_dirs(config: Dict[str, Any]) -> List[Path]:
    dataset_profile = config.get("data", {}).get("dataset_profile", "sciwebdisc")
    current_namespace = resolve_dataset_cache_namespace(dataset_profile)
    return [Path("cache") / "embeddings" / current_namespace / "query_cache"]


def semantic_field_bound_query_namespaced_cache_dataset_dirs(config: Dict[str, Any]) -> List[Path]:
    dataset_profile = config.get("data", {}).get("dataset_profile", "sciwebdisc")
    current_namespace = resolve_dataset_cache_namespace(dataset_profile)
    return [Path("cache") / "embeddings" / current_namespace / semantic_fields_dir(config)]


def legacy_semantic_fields_dir(config: Dict[str, Any]) -> str:
    fields = config.get("data_selection", {}).get("collection_fields", ["title", "abstract"])
    return "_".join(fields)


def legacy_semantic_collection_suffix(config: Dict[str, Any], fine_tune: bool, fine_tune_profile: str) -> str:
    preprocessing = config.get("preprocessing", {})
    normalization_enabled = preprocessing.get("normalization", {}).get("enabled", False)
    norm_suffix = "_norm" if normalization_enabled else ""
    summarization_cfg = preprocessing.get("summarization", {})
    summarization_enabled = summarization_cfg.get("enabled", False)
    sum_suffix = f"_sum{summarization_cfg.get('sentences', 2)}" if summarization_enabled else ""
    chunking_cfg = config.get("retrieval_chunking", {})
    chunking_enabled = chunking_cfg.get("enabled", False)
    chunking_suffix = "_chunked" if chunking_enabled else ""
    overlap_suffix = f"_fixed{chunking_cfg.get('overlap_size', 100)}" if chunking_enabled else ""
    fine_suffix = f"_finetuned_{fine_tune_profile}" if fine_tune else ""
    return f"{norm_suffix}{sum_suffix}{chunking_suffix}{overlap_suffix}{fine_suffix}".strip("_")


def legacy_semantic_query_suffix(config: Dict[str, Any], fine_tune: bool, fine_tune_profile: str) -> str:
    return legacy_semantic_query_suffixes(config, fine_tune, fine_tune_profile)[0]


def legacy_semantic_query_suffixes(config: Dict[str, Any], fine_tune: bool, fine_tune_profile: str) -> List[str]:
    preprocessing = config.get("preprocessing", {})
    normalization_enabled = preprocessing.get("normalization", {}).get("enabled", False)
    norm_suffix = "_norm" if normalization_enabled else ""
    summarization_cfg = preprocessing.get("summarization", {})
    summarization_enabled = summarization_cfg.get("enabled", False)
    sum_suffix = f"_sum{summarization_cfg.get('sentences', 2)}" if summarization_enabled else ""
    chunking_cfg = config.get("retrieval_chunking", {})
    chunking_enabled = chunking_cfg.get("enabled", False)
    chunking_suffix = "_chunked" if chunking_enabled else ""
    overlap_suffix = f"_fixed{chunking_cfg.get('overlap_size', 100)}" if chunking_enabled else ""
    fine_suffix = f"_finetuned_{fine_tune_profile}" if fine_tune else ""

    query_label_variants: List[List[str]] = []
    all_query_labels = resolve_query_preprocessing_labels(config)
    query_label_variants.append(all_query_labels)
    without_qdocnorm = [label for label in all_query_labels if label != "qdocnorm"]
    if without_qdocnorm != all_query_labels:
        query_label_variants.append(without_qdocnorm)

    suffixes: List[str] = []
    seen = set()
    for labels in query_label_variants:
        query_suffix = f"_{'_'.join(labels)}" if labels else ""
        variants = [
            f"{norm_suffix}{sum_suffix}{query_suffix}{chunking_suffix}{overlap_suffix}{fine_suffix}",
            f"{norm_suffix}{sum_suffix}{chunking_suffix}{overlap_suffix}{query_suffix}{fine_suffix}",
        ]
        for variant in variants:
            normalized = variant.strip("_")
            if normalized not in seen:
                seen.add(normalized)
                suffixes.append(normalized)
    return suffixes
