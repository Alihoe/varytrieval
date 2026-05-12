from __future__ import annotations

import hashlib
from typing import Any, Dict, Tuple


def is_dual_encoder_config(model_cfg: Dict[str, Any]) -> bool:
    if bool(model_cfg.get("dual_encoder", False)):
        return True
    query_model_name = model_cfg.get("query_model_name")
    document_model_name = model_cfg.get("document_model_name")
    if query_model_name and document_model_name and str(query_model_name) != str(document_model_name):
        return True
    return False


def resolve_encoder_model_names(model_key: str, model_cfg: Dict[str, Any]) -> Tuple[bool, str, str]:
    query_model_name = str(model_cfg.get("query_model_name") or model_key)
    document_model_name = str(model_cfg.get("document_model_name") or model_key)
    dual_enabled = is_dual_encoder_config(model_cfg)

    if dual_enabled and not document_model_name:
        raise ValueError(
            f"Dual encoder config for '{model_key}' requires document_model_name."
        )

    if not dual_enabled and query_model_name != document_model_name:
        raise ValueError(
            f"Single-encoder config for '{model_key}' has different query/document models. "
            "Set dual_encoder: true to use different encoders."
        )

    return dual_enabled, query_model_name, document_model_name


def semantic_model_safe_id(model_key: str, model_cfg: Dict[str, Any]) -> str:
    safe_key = model_key.replace("/", "_")
    dual_enabled, query_model_name, document_model_name = resolve_encoder_model_names(model_key, model_cfg)
    if not dual_enabled:
        return safe_key
    pair = f"{query_model_name}||{document_model_name}"
    pair_hash = hashlib.md5(pair.encode("utf-8")).hexdigest()[:10]
    return f"{safe_key}__dual_{pair_hash}"


def semantic_component_key(model_key: str, model_cfg: Dict[str, Any], fine_suffix: str = "") -> str:
    return f"SemanticRetriever_{semantic_model_safe_id(model_key, model_cfg)}{fine_suffix}"


def semantic_display_name(model_key: str, model_cfg: Dict[str, Any]) -> str:
    dual_enabled, query_model_name, document_model_name = resolve_encoder_model_names(model_key, model_cfg)
    if not dual_enabled:
        return model_key.split("/")[-1]
    q_short = query_model_name.split("/")[-1]
    d_short = document_model_name.split("/")[-1]
    if q_short == d_short:
        return q_short
    return f"dual_{q_short}_{d_short}"


def resolve_semantic_model_reference(model_ref: str, semantic_models: Dict[str, Dict[str, Any]]) -> str | None:
    if not model_ref:
        return None

    if model_ref in semantic_models:
        return model_ref

    for model_key, model_cfg in semantic_models.items():
        component_key = semantic_component_key(model_key, model_cfg)
        safe_id = semantic_model_safe_id(model_key, model_cfg)
        if model_ref in {component_key, safe_id, f"SemanticRetriever_{safe_id}"}:
            return model_key

    return None
