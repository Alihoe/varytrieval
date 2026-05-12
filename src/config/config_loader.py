import re
import yaml
from pathlib import Path
from typing import Dict, Any, List

DATASET_PROFILES: Dict[str, Dict[str, Any]] = {
    "sciwebdisc": {
        "base_dir": "data/ScientificWebDiscourse",
        "collection_file": "subtask4b_collection_data.pkl",
        "collection_format": "pickle",
        "train_query_file": "subtask4b_query_tweets_train.tsv",
        "dev_query_file": "subtask4b_query_tweets_dev.tsv",
        "test_query_file": "subtask4b_query_tweets_test_gold.tsv",
        "query_file_format": "tsv",
        "query_id_field": "post_id",
        "query_text_source_field": "tweet_text",
        "query_doc_id_field": "cord_uid",
        "collection_id_field": "cord_uid",
        "collection_field_aliases": {},
    },
    "sciweb2026_en": {
        "base_dir": "data/SciWeb2026",
        "collection_file": "collection_data.json",
        "collection_format": "json",
        "train_query_file": "en_train.json",
        "dev_query_file": "en_dev.json",
        "test_query_file": ["final_en_test.json", "en_test.json"],
        "query_file_format": "json",
        "query_id_field": "index",
        "query_text_source_field": "text",
        "query_doc_id_field": "pubkey",
        "collection_id_field": "pubkey",
        "collection_field_aliases": {
            "venue": "journal",
        },
    },
    "sciweb2026_de": {
        "base_dir": "data/SciWeb2026",
        "collection_file": "collection_data.json",
        "collection_format": "json",
        "train_query_file": "de_train.json",
        "dev_query_file": "de_dev.json",
        "test_query_file": ["final_de_test.json", "de_test.json"],
        "query_file_format": "json",
        "query_id_field": "index",
        "query_text_source_field": "text",
        "query_doc_id_field": "pubkey",
        "collection_id_field": "pubkey",
        "collection_field_aliases": {
            "venue": "journal",
        },
    },
    "sciweb2026_fr": {
        "base_dir": "data/SciWeb2026",
        "collection_file": "collection_data.json",
        "collection_format": "json",
        "train_query_file": "fr_train.json",
        "dev_query_file": "fr_dev.json",
        "test_query_file": ["final_fr_test.json", "fr_test.json"],
        "query_file_format": "json",
        "query_id_field": "index",
        "query_text_source_field": "text",
        "query_doc_id_field": "pubkey",
        "collection_id_field": "pubkey",
        "collection_field_aliases": {
            "venue": "journal",
        },
    },
}

ALL_DATA_FINE_TUNING_SOURCE = "all_data"
SCIWEBDISC_PLUS_DE_FINE_TUNING_SOURCE = "sciwebdisc_plus_de"
SCIWEBDISC_TRAINDEVTEST_FINE_TUNING_SOURCE = "sciwebdisc_traindevtest"

DATASET_ARTIFACT_NAMESPACES: Dict[str, str] = {
    "sciwebdisc": "ScientificWebDiscourse",
    "sciweb2026_en": "SciWeb2026_en",
    "sciweb2026_de": "SciWeb2026_de",
    "sciweb2026_fr": "SciWeb2026_fr",
}

DATASET_LEGACY_ARTIFACT_NAMESPACES: Dict[str, List[str]] = {
    "sciwebdisc": ["ScientificWebDiscourse"],
    "sciweb2026_en": ["SciWeb2026_en", "SciWeb2026"],
    "sciweb2026_de": ["SciWeb2026_de", "SciWeb2026"],
    "sciweb2026_fr": ["SciWeb2026_fr", "SciWeb2026"],
}

DATASET_CACHE_NAMESPACES: Dict[str, str] = {
    "sciwebdisc": "ScientificWebDiscourse",
    "sciweb2026_en": "SciWeb2026",
    "sciweb2026_de": "SciWeb2026_de",
    "sciweb2026_fr": "SciWeb2026_fr",
}

DATASET_LEGACY_CACHE_NAMESPACES: Dict[str, List[str]] = {
    "sciwebdisc": ["ScientificWebDiscourse"],
    "sciweb2026_en": ["SciWeb2026"],
    "sciweb2026_de": ["SciWeb2026", "SciWeb2026_de"],
    "sciweb2026_fr": ["SciWeb2026", "SciWeb2026_fr"],
}

DATASET_COLLECTION_CACHE_NAMESPACES: Dict[str, str] = {
    "sciwebdisc": "ScientificWebDiscourse",
    "sciweb2026_en": "SciWeb2026",
    "sciweb2026_de": "SciWeb2026",
    "sciweb2026_fr": "SciWeb2026",
}

DATASET_COLLECTION_LEGACY_CACHE_NAMESPACES: Dict[str, List[str]] = {
    "sciwebdisc": ["ScientificWebDiscourse"],
    "sciweb2026_en": ["SciWeb2026"],
    "sciweb2026_de": ["SciWeb2026", "SciWeb2026_de"],
    "sciweb2026_fr": ["SciWeb2026", "SciWeb2026_fr"],
}


_LABEL_TOKEN_RE = re.compile(r"[^A-Za-z0-9.-]+")
NEGATIVE_PROFILE_ALIASES: Dict[str, str] = {
    "": "none",
    "none": "none",
    "non": "none",
    "normal": "none",
    "base": "none",
    "zero": "none",
    "0": "none",
    "one": "one",
    "one_neg": "one",
    "one_negative": "one",
    "1": "one",
    "hard": "five",
    "five": "five",
    "five_neg": "five",
    "five_negatives": "five",
    "five_negative": "five",
    "5": "five",
    "ten": "ten",
    "ten_neg": "ten",
    "ten_negatives": "ten",
    "10": "ten",
    "fifteen_hard": "fifteen_hard",
    "fifteen-hard": "fifteen_hard",
    "fifteenhard": "fifteen_hard",
    "15": "fifteen_hard",
}


def _label_token(value: Any) -> str:
    token = _LABEL_TOKEN_RE.sub("-", str(value or "").strip()).strip("-").lower()
    return token or "unknown"


def _compact_emotionality_model_name(value: Any) -> str:
    token = _label_token(str(value or "").split("/")[-1])
    replacements = {
        "distilbert-base-uncased-finetuned-sst-2-english": "distilbert-sst2",
        "cardiffnlp-twitter-roberta-base-sentiment-latest": "twitter-roberta-sentiment",
    }
    return replacements.get(token, token)


def resolve_emotionality_rewrite_label(emo_cfg: Dict[str, Any]) -> str:
    mode = str(emo_cfg.get("threshold_mode", "train_quantile")).strip().lower()
    detector = _compact_emotionality_model_name(emo_cfg.get("detector_model"))
    provider = _label_token(emo_cfg.get("provider", "ollama"))
    model = _compact_emotionality_model_name(emo_cfg.get("model", "llama3.2:3b"))
    prompt_version = _label_token(emo_cfg.get("prompt_version", "v1"))
    if mode == "fixed":
        threshold_part = f"fixed{float(emo_cfg.get('threshold_value', 0.5)):.4f}"
    else:
        threshold_part = f"q{float(emo_cfg.get('threshold_quantile', 0.5)):.4f}"
    return f"qemo_{detector}_{provider}_{model}_{prompt_version}_{threshold_part}"


def resolve_translation_label(translation_cfg: Dict[str, Any], dataset_profile: str) -> str:
    if not bool(translation_cfg.get("enabled", False)):
        return ""

    profile = str(dataset_profile or "").strip().lower()
    rules = translation_cfg.get("rules", {}) or {}
    rule = None
    if isinstance(rules, dict):
        if isinstance(rules.get(profile), dict):
            rule = rules.get(profile)
        elif isinstance(rules.get("default"), dict):
            rule = rules.get("default")
    if rule is None and not rules:
        # Convenience defaults for SciWeb2026 language profiles.
        if profile.endswith("_de"):
            rule = {"source_lang": "german", "target_lang": "english"}
        elif profile.endswith("_fr"):
            rule = {"source_lang": "french", "target_lang": "german"}

    def lang_token(value: Any) -> str:
        raw = str(value or "").strip().lower()
        mapping = {
            "de": "de",
            "german": "de",
            "deutsch": "de",
            "en": "en",
            "english": "en",
            "fr": "fr",
            "french": "fr",
            "francais": "fr",
            "français": "fr",
        }
        return mapping.get(raw, raw or "xx")

    if not isinstance(rule, dict):
        return ""

    source_raw = str(rule.get("source_lang") or rule.get("source_language") or "").strip()
    target_raw = str(rule.get("target_lang") or rule.get("target_language") or "").strip()
    if not source_raw or not target_raw:
        return ""

    provider = _label_token(translation_cfg.get("provider", "ollama"))
    model = _label_token(str(translation_cfg.get("model", "unknown")).split("/")[-1])
    src = lang_token(source_raw)
    tgt = lang_token(target_raw)
    return f"qtrans_{src}2{tgt}_{provider}_{model}"


def resolve_training_data_source(model_cfg: Dict[str, Any]) -> str:
    return resolve_negative_profile(model_cfg)


def canonical_negative_profile(value: Any) -> str:
    token = str(value or "").strip().lower()
    if token not in NEGATIVE_PROFILE_ALIASES:
        supported = ", ".join(sorted(k for k in NEGATIVE_PROFILE_ALIASES if k))
        raise ValueError(
            f"Unsupported negative profile: {value}. Supported values/aliases: {supported}"
        )
    return NEGATIVE_PROFILE_ALIASES[token]


def resolve_negative_profile(model_cfg: Dict[str, Any]) -> str:
    if "negative_profile" in model_cfg:
        return canonical_negative_profile(model_cfg.get("negative_profile"))
    if "data_source" in model_cfg:
        return canonical_negative_profile(model_cfg.get("data_source"))
    if bool(model_cfg.get("use_hard_negatives", False)):
        return "five"
    return "none"


def resolve_negative_count(model_cfg: Dict[str, Any]) -> int:
    profile = resolve_negative_profile(model_cfg)
    if profile == "one":
        return 1
    if profile == "five":
        return 5
    if profile == "ten":
        return 10
    if profile == "fifteen_hard":
        return 15
    return 0


def resolve_fine_tune_profile_aliases(model_cfg: Dict[str, Any]) -> List[str]:
    method = resolve_fine_tune_method(model_cfg)
    profile = resolve_negative_profile(model_cfg)
    aliases = []

    def add(value: str) -> None:
        if value not in aliases:
            aliases.append(value)

    if method == "full":
        mapping = {
            "none": ["full_none", "full_normal"],
            "one": ["full_one", "full_one_neg"],
            "five": ["full_five", "full_hard", "full_five_negatives"],
            "ten": ["full_ten", "full_10", "full_ten_negatives"],
            "fifteen_hard": ["full_fifteen_hard", "full_15", "full_fifteen-hard"],
        }
    else:
        mapping = {
            "none": ["none", "normal"],
            "one": ["one", "one_neg"],
            "five": ["five", "hard", "five_negatives"],
            "ten": ["ten", "10", "ten_negatives"],
            "fifteen_hard": ["fifteen_hard", "15", "fifteen-hard"],
        }
    for alias in mapping[profile]:
        add(alias)
    return aliases


def resolve_fine_tune_method(model_cfg: Dict[str, Any]) -> str:
    method = str(model_cfg.get("fine_tune_method", "adapter")).strip().lower()
    if method not in {"adapter", "full"}:
        return "adapter"
    return method


def resolve_fine_tune_profile(model_cfg: Dict[str, Any]) -> str:
    data_source = resolve_negative_profile(model_cfg)
    method = resolve_fine_tune_method(model_cfg)
    if method == "adapter":
        return data_source
    return f"full_{data_source}"


def resolve_dataset_artifact_namespace(dataset_profile: Any) -> str:
    profile = str(dataset_profile or "sciwebdisc").strip().lower()
    if profile == ALL_DATA_FINE_TUNING_SOURCE:
        return "AllData"
    if profile == SCIWEBDISC_PLUS_DE_FINE_TUNING_SOURCE:
        return "ScientificWebDiscoursePlusSciWeb2026_de"
    if profile == SCIWEBDISC_TRAINDEVTEST_FINE_TUNING_SOURCE:
        return "ScientificWebDiscourseTrainDevTest"
    if profile not in DATASET_ARTIFACT_NAMESPACES:
        supported = ", ".join(sorted(DATASET_ARTIFACT_NAMESPACES))
        raise ValueError(
            f"Unsupported dataset profile for artifact namespace resolution: {profile}. "
            f"Supported profiles: {supported}"
        )
    return DATASET_ARTIFACT_NAMESPACES[profile]


def resolve_dataset_legacy_artifact_namespaces(dataset_profile: Any) -> List[str]:
    profile = str(dataset_profile or "sciwebdisc").strip().lower()
    if profile == ALL_DATA_FINE_TUNING_SOURCE:
        return ["AllData"]
    if profile == SCIWEBDISC_PLUS_DE_FINE_TUNING_SOURCE:
        return ["ScientificWebDiscoursePlusSciWeb2026_de"]
    if profile == SCIWEBDISC_TRAINDEVTEST_FINE_TUNING_SOURCE:
        return ["ScientificWebDiscourseTrainDevTest"]
    if profile not in DATASET_LEGACY_ARTIFACT_NAMESPACES:
        supported = ", ".join(sorted(DATASET_LEGACY_ARTIFACT_NAMESPACES))
        raise ValueError(
            f"Unsupported dataset profile for legacy artifact namespace resolution: {profile}. "
            f"Supported profiles: {supported}"
        )
    return list(DATASET_LEGACY_ARTIFACT_NAMESPACES[profile])


def resolve_dataset_cache_namespace(dataset_profile: Any) -> str:
    profile = str(dataset_profile or "sciwebdisc").strip().lower()
    if profile not in DATASET_CACHE_NAMESPACES:
        supported = ", ".join(sorted(DATASET_CACHE_NAMESPACES))
        raise ValueError(
            f"Unsupported dataset profile for cache namespace resolution: {profile}. "
            f"Supported profiles: {supported}"
        )
    return DATASET_CACHE_NAMESPACES[profile]


def resolve_dataset_legacy_cache_namespaces(dataset_profile: Any) -> List[str]:
    profile = str(dataset_profile or "sciwebdisc").strip().lower()
    if profile not in DATASET_LEGACY_CACHE_NAMESPACES:
        supported = ", ".join(sorted(DATASET_LEGACY_CACHE_NAMESPACES))
        raise ValueError(
            f"Unsupported dataset profile for legacy cache namespace resolution: {profile}. "
            f"Supported profiles: {supported}"
        )
    return list(DATASET_LEGACY_CACHE_NAMESPACES[profile])


def resolve_collection_cache_namespace(dataset_profile: Any) -> str:
    profile = str(dataset_profile or "sciwebdisc").strip().lower()
    if profile not in DATASET_COLLECTION_CACHE_NAMESPACES:
        supported = ", ".join(sorted(DATASET_COLLECTION_CACHE_NAMESPACES))
        raise ValueError(
            f"Unsupported dataset profile for collection cache namespace resolution: {profile}. "
            f"Supported profiles: {supported}"
        )
    return DATASET_COLLECTION_CACHE_NAMESPACES[profile]


def resolve_collection_legacy_cache_namespaces(dataset_profile: Any) -> List[str]:
    profile = str(dataset_profile or "sciwebdisc").strip().lower()
    if profile not in DATASET_COLLECTION_LEGACY_CACHE_NAMESPACES:
        supported = ", ".join(sorted(DATASET_COLLECTION_LEGACY_CACHE_NAMESPACES))
        raise ValueError(
            f"Unsupported dataset profile for collection legacy cache namespace resolution: {profile}. "
            f"Supported profiles: {supported}"
        )
    return list(DATASET_COLLECTION_LEGACY_CACHE_NAMESPACES[profile])


def resolve_fine_tuning_source_profile(config: Dict[str, Any], model_cfg: Dict[str, Any]) -> str:
    source_profile = model_cfg.get("fine_tuning_source")
    if source_profile in (None, ""):
        source_profile = config.get("data", {}).get("dataset_profile", "sciwebdisc")
    source_profile = str(source_profile).strip().lower()
    if source_profile == ALL_DATA_FINE_TUNING_SOURCE:
        return source_profile
    if source_profile == SCIWEBDISC_PLUS_DE_FINE_TUNING_SOURCE:
        return source_profile
    if source_profile == SCIWEBDISC_TRAINDEVTEST_FINE_TUNING_SOURCE:
        return source_profile
    if source_profile not in DATASET_PROFILES:
        supported = ", ".join(sorted(DATASET_PROFILES))
        raise ValueError(
            f"Unsupported semantic_models fine_tuning_source: {source_profile}. "
            f"Supported profiles: {supported}, {ALL_DATA_FINE_TUNING_SOURCE}, "
            f"{SCIWEBDISC_PLUS_DE_FINE_TUNING_SOURCE}, {SCIWEBDISC_TRAINDEVTEST_FINE_TUNING_SOURCE}"
        )
    return source_profile


def resolve_query_preprocessing_labels(config: Dict[str, Any]) -> List[str]:
    query_preproc = config.get("preprocessing", {}).get("query_preprocessing", {})
    labels: List[str] = []
    if bool(query_preproc.get("normalize", {}).get("enabled", False)):
        labels.append("qdocnorm")
    if bool(query_preproc.get("strip_tweet_artifacts", {}).get("enabled", False)):
        labels.append("qstrip")
    if bool(query_preproc.get("expand_contractions", {}).get("enabled", False)):
        labels.append("qexpand")
    translation_cfg = query_preproc.get("translation", {})
    if bool(translation_cfg.get("enabled", False)):
        dataset_profile = str(config.get("data", {}).get("dataset_profile", "") or "").strip().lower()
        label = resolve_translation_label(translation_cfg, dataset_profile)
        if label:
            labels.append(label)
    emo_cfg = query_preproc.get("emotionality_rewrite", {})
    if bool(emo_cfg.get("enabled", False)):
        labels.append(resolve_emotionality_rewrite_label(emo_cfg))
    return labels


def load_config(config_path: str) -> Dict[str, Any]:
    config_file = Path(config_path)

    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    if not config_file.is_file():
        raise ValueError(f"Config path is not a file: {config_path}")

    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    config = _set_default_config(config)
    _validate_preprocessing_exclusivity(config)
    _validate_semantic_model_configs(config)

    return config


def _validate_preprocessing_exclusivity(config: Dict[str, Any]) -> None:
    preprocessing = config.get('preprocessing', {})
    summarization_enabled = bool(preprocessing.get('summarization', {}).get('enabled', False))
    if not summarization_enabled:
        return
    enabled_other_methods = []
    if bool(preprocessing.get('normalization', {}).get('enabled', False)):
        enabled_other_methods.append('normalization')
    if enabled_other_methods:
        methods = ", ".join(enabled_other_methods)
        raise ValueError(
            "Invalid preprocessing config: summarization is enabled, so no other preprocessing methods may be "
            f"enabled (found: {methods})."
        )

def _validate_semantic_model_configs(config: Dict[str, Any]) -> None:
    semantic_models = config.get("semantic_models", {})
    for model_key, model_cfg in semantic_models.items():
        if not isinstance(model_cfg, dict):
            continue
        dual_encoder = bool(model_cfg.get("dual_encoder", False))
        has_query = bool(model_cfg.get("query_model_name"))
        has_doc = bool(model_cfg.get("document_model_name"))
        if dual_encoder and not (has_doc or has_query):
            raise ValueError(
                f"Invalid semantic_models config for '{model_key}': "
                "dual_encoder=true requires at least document_model_name (or both query/document model names)."
            )
        use_remote_adapter = bool(model_cfg.get("use_remote_adapter", False))
        remote_adapter_model_name = model_cfg.get("remote_adapter_model_name")
        if use_remote_adapter and not remote_adapter_model_name:
            raise ValueError(
                f"Invalid semantic_models config for '{model_key}': "
                "use_remote_adapter=true requires remote_adapter_model_name."
            )
        fine_tuning_source = model_cfg.get("fine_tuning_source")
        source_profile = None
        if fine_tuning_source not in (None, ""):
            source_profile = str(fine_tuning_source).strip().lower()
            if (
                source_profile not in {
                    ALL_DATA_FINE_TUNING_SOURCE,
                    SCIWEBDISC_PLUS_DE_FINE_TUNING_SOURCE,
                    SCIWEBDISC_TRAINDEVTEST_FINE_TUNING_SOURCE,
                }
                and source_profile not in DATASET_PROFILES
            ):
                supported = ", ".join(sorted(DATASET_PROFILES))
                raise ValueError(
                    f"Invalid semantic_models config for '{model_key}': "
                    f"fine_tuning_source='{fine_tuning_source}' is unsupported. "
                    f"Supported profiles: {supported}, {ALL_DATA_FINE_TUNING_SOURCE}, "
                    f"{SCIWEBDISC_PLUS_DE_FINE_TUNING_SOURCE}, {SCIWEBDISC_TRAINDEVTEST_FINE_TUNING_SOURCE}"
                )
        if "negative_profile" in model_cfg:
            canonical_negative_profile(model_cfg.get("negative_profile"))

        fine_tune_method = resolve_fine_tune_method(model_cfg)
        negative_profile = resolve_negative_profile(model_cfg)
        if source_profile == SCIWEBDISC_PLUS_DE_FINE_TUNING_SOURCE:
            if fine_tune_method != "adapter":
                raise ValueError(
                    f"Invalid semantic_models config for '{model_key}': "
                    "fine_tuning_source='sciwebdisc_plus_de' only supports fine_tune_method='adapter'."
                )
            if negative_profile != "five":
                raise ValueError(
                    f"Invalid semantic_models config for '{model_key}': "
                    "fine_tuning_source='sciwebdisc_plus_de' only supports negative_profile='five'. "
                    f"Got negative_profile='{negative_profile}'."
                )

    cross_encoder_cfg = config.get("cross_encoder", {})
    if bool(cross_encoder_cfg.get("enabled", False)):
        model_name = str(cross_encoder_cfg.get("reranker_model", "") or "").strip()
        if not model_name:
            raise ValueError("Invalid cross_encoder config: enabled=true requires reranker_model.")
        candidate_depth = int(cross_encoder_cfg.get("candidate_depth", cross_encoder_cfg.get("rerank_top_k", 20)))
        if candidate_depth <= 0:
            raise ValueError("Invalid cross_encoder config: candidate_depth must be >= 1.")

    llm_reranker_cfg = config.get("llm_reranker", {})
    if bool(llm_reranker_cfg.get("enabled", False)):
        model_name = str(llm_reranker_cfg.get("model", "") or "").strip()
        if not model_name:
            raise ValueError("Invalid llm_reranker config: enabled=true requires model.")
        mode = str(llm_reranker_cfg.get("mode", "listwise_5") or "listwise_5").strip().lower()
        supported_modes = {"listwise_5", "listwise_20", "pairwise_5", "pairwise_20"}
        if mode not in supported_modes:
            raise ValueError(
                "Invalid llm_reranker config: mode must be one of "
                f"{', '.join(sorted(supported_modes))}."
            )

    submission_preparer_cfg = config.get("submission_preparer", {})
    if bool(submission_preparer_cfg.get("enabled", False)):
        top_k = int(submission_preparer_cfg.get("top_k", 5))
        if top_k != 5:
            raise ValueError("Invalid submission_preparer config: top_k must be exactly 5 for submission output.")
        fill_component = submission_preparer_cfg.get("fill_component")
        if fill_component is not None and not str(fill_component).strip():
            raise ValueError(
                "Invalid submission_preparer config: fill_component must be a non-empty component name when set."
            )

    hardness_cfg = config.get("hardness_detector", {})
    if bool(hardness_cfg.get("enabled", False)):
        encoder_model = str(hardness_cfg.get("encoder_model", "") or "").strip()
        if not encoder_model:
            raise ValueError("Invalid hardness_detector config: enabled=true requires encoder_model.")
        if not isinstance(hardness_cfg.get("comparison_semantic_models", []), list):
            raise ValueError(
                "Invalid hardness_detector config: comparison_semantic_models must be a list."
            )
        label_top_k = int(hardness_cfg.get("label_top_k", 5))
        label_top_m = int(hardness_cfg.get("label_top_m", 100))
        if label_top_k <= 0 or label_top_m <= 0 or label_top_m < label_top_k:
            raise ValueError(
                "Invalid hardness_detector config: require 1 <= label_top_k <= label_top_m."
            )


def _set_default_config(config: Dict[str, Any]) -> Dict[str, Any]:
    def _set_candidate_reranker_defaults(component_cfg: Dict[str, Any]) -> None:
        rerank_cfg = component_cfg.setdefault('candidate_reranker', {})
        rerank_cfg.setdefault('enabled', False)
        rerank_cfg.setdefault('model', None)

    if 'data' not in config:
        config['data'] = {}

    config['data'].setdefault('dataset_profile', 'sciwebdisc')
    dataset_profile = str(config['data'].get('dataset_profile', 'sciwebdisc')).strip().lower()
    if dataset_profile not in DATASET_PROFILES:
        supported = ", ".join(sorted(DATASET_PROFILES))
        raise ValueError(
            f"Unsupported data.dataset_profile: {dataset_profile}. Supported profiles: {supported}"
        )

    for key, value in DATASET_PROFILES[dataset_profile].items():
        if key not in config['data']:
            config['data'][key] = value

    data_defaults = {
        'output_dir': 'results'
    }

    for key, default_value in data_defaults.items():
        if key not in config['data']:
            config['data'][key] = default_value

    if 'preprocessing' not in config:
        config['preprocessing'] = {}

    preprocessing_defaults = {
        'fallback_to_title': True
    }

    for key, default_value in preprocessing_defaults.items():
        if key not in config['preprocessing']:
            config['preprocessing'][key] = default_value

    normalization_cfg = config['preprocessing'].setdefault('normalization', {})
    normalization_cfg.setdefault('enabled', False)

    summarization_cfg = config['preprocessing'].setdefault('summarization', {})
    summarization_cfg.setdefault('enabled', False)
    summarization_cfg.setdefault('model', 'llama3.2:3b')
    summarization_cfg.setdefault('sentences', 2)

    query_preproc_cfg = config['preprocessing'].setdefault('query_preprocessing', {})
    normalize_cfg = query_preproc_cfg.setdefault('normalize', {})
    normalize_cfg.setdefault('enabled', False)
    strip_cfg = query_preproc_cfg.setdefault('strip_tweet_artifacts', {})
    strip_cfg.setdefault('enabled', False)
    expand_cfg = query_preproc_cfg.setdefault('expand_contractions', {})
    expand_cfg.setdefault('enabled', False)
    emotionality_cfg = query_preproc_cfg.setdefault('emotionality_rewrite', {})
    emotionality_cfg.setdefault('enabled', False)
    emotionality_cfg.setdefault('detector_model', 'distilbert-base-uncased-finetuned-sst-2-english')
    emotionality_cfg.setdefault('threshold_mode', 'train_quantile')
    emotionality_cfg.setdefault('threshold_quantile', 0.75)
    emotionality_cfg.setdefault('threshold_value', None)
    emotionality_cfg.setdefault('provider', 'ollama')
    emotionality_cfg.setdefault('model', 'llama3.2:3b')
    emotionality_cfg.setdefault('prompt_version', 'v3')
    emotionality_cfg.setdefault('apply_splits', ['dev', 'test'])
    emotionality_cfg.setdefault('max_retries', 3)
    emotionality_cfg.setdefault('cache_rewrites', True)
    emotionality_cfg.setdefault('save_tsv', True)

    if 'data_selection' not in config:
        config['data_selection'] = {}

    data_selection_defaults = {
        'collection_fields': ['title', 'abstract'],
        'query_field': 'tweet_text',
        'separator': ' '
    }

    for key, default_value in data_selection_defaults.items():
        if key not in config['data_selection']:
            config['data_selection'][key] = default_value

    if 'output' not in config:
        config['output'] = {}

    output_defaults = {
        'predictions_dir': 'results',
        'predictions_file': 'predictions_{dataset}.tsv',
        'hard_cases_file': 'hard_cases_{dataset}.tsv',
        'stats_file': 'stats_{dataset}.txt'
    }

    for key, default_value in output_defaults.items():
        if key not in config['output']:
            config['output'][key] = default_value

    if 'components' not in config:
        config['components'] = {}

    components_defaults = {
        'quote_detector': {'enabled': False},
        'quote_detector_de': {'enabled': False},
        'quote_detector_fr': {'enabled': False},
        'journal_detector': {'enabled': False, 'raw_query': True},
        'journal_detector_en': {'enabled': False, 'raw_query': True},
        'journal_detector_de': {'enabled': False, 'raw_query': True},
        'journal_detector_fr': {'enabled': False, 'raw_query': True},
        'author_detector': {'enabled': False},
        'author_detector_en': {'enabled': False},
        'author_detector_de': {'enabled': False},
        'author_detector_fr': {'enabled': False},
        'title_matcher': {'enabled': False},
        'title_matcher_en': {'enabled': False},
        'bm25': {'enabled': True},
        'semantic_mpnet': {'enabled': True, 'model_name': 'sentence-transformers/all-mpnet-base-v2'},
        'semantic_specter': {'enabled': True, 'model_name': 'allenai/specter'},
        'semantic_qwen': {'enabled': False, 'model_name': ''}
    }

    for comp_key, comp_defaults in components_defaults.items():
        if comp_key not in config['components']:
            config['components'][comp_key] = comp_defaults
        else:
            for key, default_value in comp_defaults.items():
                if key not in config['components'][comp_key]:
                    config['components'][comp_key][key] = default_value

    for component_key in (
        'quote_detector',
        'quote_detector_de',
        'quote_detector_fr',
        'journal_detector',
        'journal_detector_en',
        'journal_detector_de',
        'journal_detector_fr',
        'author_detector',
        'author_detector_en',
        'author_detector_de',
        'author_detector_fr',
        'title_matcher',
        'title_matcher_en',
    ):
        component_cfg = config['components'].setdefault(component_key, {})
        _set_candidate_reranker_defaults(component_cfg)

    string_similarity_cfg = config['components'].setdefault('string_similarity', {})
    string_similarity_cfg.setdefault('enabled', False)
    string_similarity_cfg.setdefault('variant', 'balanced')
    string_similarity_cfg.setdefault('target_precision', 0.99)
    config['components'].setdefault('token_similarity', {'enabled': False, 'variant': 'balanced'})
    config['components'].setdefault('named_entity', {'enabled': False, 'variant': 'balanced', 'target_precision': 0.99})
    config['components'].setdefault('covid_term', {'enabled': False, 'variant': 'hybrid', 'target_precision': 0.99})

    if 'retrieval' not in config:
        config['retrieval'] = {}

    retrieval_defaults = {
        'top_k': 5
    }

    for key, default_value in retrieval_defaults.items():
        if key not in config['retrieval']:
            config['retrieval'][key] = default_value

    if 'retrieval_chunking' not in config:
        config['retrieval_chunking'] = {}

    retrieval_chunking_defaults = {
        'enabled': False
    }

    for key, default_value in retrieval_chunking_defaults.items():
        if key not in config['retrieval_chunking']:
            config['retrieval_chunking'][key] = default_value

    if 'cross_encoder' not in config:
        config['cross_encoder'] = {}

    cross_encoder_defaults = {
        'enabled': False,
        'reranker_model': 'BAAI/bge-reranker-v2-gemma',
        'candidate_depth': 20,
        'fine_tune': False,
        'train_batch_size': 4,
        # Inference knobs (these are safe defaults; override per machine/model).
        'inference_batch_size': 8,
        # If set, overrides the derived max_length used at inference time.
        # Smaller values can materially speed up reranking.
        'max_length': None,
        # Enable mixed precision on CUDA to speed up inference.
        'autocast': True,
        # One of: "auto", "bf16", "fp16"
        'autocast_dtype': 'auto',
        # Optional (PyTorch 2+) compile for faster steady-state inference.
        'torch_compile': False,
        # Passed through to torch.compile(mode=...). Common: "reduce-overhead", "max-autotune"
        'compile_mode': 'reduce-overhead',
    }

    for key, default_value in cross_encoder_defaults.items():
        if key not in config['cross_encoder']:
            config['cross_encoder'][key] = default_value

    if 'llm_reranker' not in config:
        config['llm_reranker'] = {}

    llm_reranker_defaults = {
        'enabled': False,
        'model': 'gemma3:4b',
        'mode': 'listwise_5',
        'only_fallback': True,
    }

    for key, default_value in llm_reranker_defaults.items():
        if key not in config['llm_reranker']:
            config['llm_reranker'][key] = default_value

    submission_preparer_cfg = config.setdefault('submission_preparer', {})
    submission_preparer_cfg.setdefault('enabled', False)
    submission_preparer_cfg.setdefault('top_k', 5)
    submission_preparer_cfg.setdefault('fill_component', '')
    submission_preparer_cfg.setdefault('index_column', 'index')
    submission_preparer_cfg.setdefault('preds_column', 'preds')

    hardness_cfg = config.setdefault('hardness_detector', {})
    hardness_cfg.setdefault('enabled', False)
    hardness_cfg.setdefault('train', False)
    hardness_cfg.setdefault('predict', False)
    hardness_cfg.setdefault('encoder_model', '')
    hardness_cfg.setdefault('comparison_semantic_models', [])
    hardness_cfg.setdefault('include_bm25', True)
    hardness_cfg.setdefault('magnet_top_k', 5)
    hardness_cfg.setdefault('magnet_zscore', 3.0)
    hardness_cfg.setdefault('magnet_min_count', 3)
    hardness_cfg.setdefault('dense_top_k', 20)
    hardness_cfg.setdefault('dense_gap_threshold', 0.02)
    hardness_cfg.setdefault('label_top_k', 5)
    hardness_cfg.setdefault('label_top_m', 100)
    hardness_cfg.setdefault('min_training_rows', 50)

    for _, model_cfg in config.get('semantic_models', {}).items():
        if isinstance(model_cfg, dict):
            model_cfg.setdefault('fine_tune', False)
            model_cfg.setdefault('fine_tune_method', 'adapter')
            if 'negative_profile' not in model_cfg:
                model_cfg['negative_profile'] = "five" if bool(model_cfg.get('use_hard_negatives', False)) else "none"
            model_cfg.setdefault('fine_tuning_source', None)
            model_cfg.setdefault('dual_encoder', False)
            model_cfg.setdefault('query_model_name', None)
            model_cfg.setdefault('document_model_name', None)
            model_cfg.setdefault('use_remote_adapter', False)
            model_cfg.setdefault('remote_adapter_model_name', None)
            model_cfg.setdefault('remote_adapter_base_model_name', None)
            model_cfg.setdefault('query_remote_adapter_model_name', None)
            model_cfg.setdefault('query_remote_adapter_base_model_name', None)

    return config


def validate_config(config: Dict[str, Any]) -> bool:
    required_sections = ['data', 'output']

    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")

    data_required = ['query_path', 'collection_path']
    output_required = ['predictions_path', 'hard_cases_path']

    for key in data_required:
        if key not in config['data']:
            raise ValueError(f"Missing required data config key: {key}")

    for key in output_required:
        if key not in config['output']:
            raise ValueError(f"Missing required output config key: {key}")

    return True


def load_and_validate_config(config_path: str) -> Dict[str, Any]:
    config = load_config(config_path)
    validate_config(config)
    return config
