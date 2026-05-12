from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

from src.components.author_detector_de import AuthorDetectorDe
from src.components.author_detector_en import AuthorDetectorEn
from src.components.author_detector_fr import AuthorDetectorFr
from src.components.cross_encoder_reranker import CrossEncoderReranker
from src.components.journal_detector_de import JournalDetectorDe
from src.components.journal_detector_en import JournalDetectorEn
from src.components.journal_detector_fr import JournalDetectorFr
from src.components.named_entity_detector import NamedEntityDetector
from src.components.preprocessor import Preprocessor
from src.components.quote_detector import QuoteDetector
from src.components.quote_detector_de import QuoteDetectorDe
from src.components.quote_detector_fr import QuoteDetectorFr
from src.components.semantic_retriever import SemanticRetriever
from src.components.submission_preparer import SubmissionPreparer
from src.components.title_matcher_en import TitleMatcherEn
from src.components.token_similarity_detector import TokenSimilarityDetector
from src.config.config_loader import load_config
from src.data.data_loader import DataLoader
from src.pipeline.retrieval_pipeline import SievePipeline


COMPONENT_BUILDERS = {
    "author_detector_de": AuthorDetectorDe,
    "author_detector_en": AuthorDetectorEn,
    "author_detector_fr": AuthorDetectorFr,
    "journal_detector_de": JournalDetectorDe,
    "journal_detector_en": JournalDetectorEn,
    "journal_detector_fr": JournalDetectorFr,
    "named_entity_detector": NamedEntityDetector,
    "quote_detector": QuoteDetector,
    "quote_detector_de": QuoteDetectorDe,
    "quote_detector_fr": QuoteDetectorFr,
    "title_matcher_en": TitleMatcherEn,
    "token_similarity_detector": TokenSimilarityDetector,
}


def _normalize_split(value: str) -> str:
    split = str(value or "test").strip().lower()
    if split == "val":
        split = "dev"
    if split not in {"train", "dev", "test"}:
        raise ValueError(f"Unsupported split: {value}")
    return split


def _build_components(config: Dict[str, Any], collection: List[Dict[str, Any]]) -> List[Any]:
    components: List[Any] = []
    for component_key in config.get("retrieval", {}).get("component_order", []):
        component_cfg = config.get("components", {}).get(component_key, {})
        if not bool(component_cfg.get("enabled", False)):
            continue
        builder = COMPONENT_BUILDERS.get(component_key)
        if builder is None:
            raise ValueError(f"Unsupported component in slim bundle: {component_key}")
        component = builder(config)
        component.set_collection(collection)
        component.set_threshold(1.0)
        component.set_mean_score(1.0)
        components.append(component)
    return components


def _build_semantic_fallback(config: Dict[str, Any], collection: List[Dict[str, Any]]) -> SemanticRetriever:
    fallback_name = str(config.get("retrieval", {}).get("fallback_component", "") or "").strip()
    if not fallback_name.startswith("SemanticRetriever_"):
        raise ValueError("Slim bundle only supports semantic fallback components.")
    model_name = fallback_name.replace("SemanticRetriever_", "", 1).replace("_", "/")
    if model_name not in config.get("semantic_models", {}):
        raise ValueError(f"Fallback model '{model_name}' is missing from semantic_models.")
    retriever = SemanticRetriever(config, model_name)
    retriever.set_collection(collection)
    retriever.set_threshold(None)
    return retriever


def _build_ground_truth(data_loader: DataLoader, split: str) -> Dict[str, str] | None:
    if split == "test":
        return None
    rows = data_loader.load_training_data(split)
    return {
        str(row.get("post_id", "")).strip(): str(row.get("cord_uid", "")).strip()
        for row in rows
        if str(row.get("post_id", "")).strip()
    }


def _save_predictions(output_path: Path, predictions: Dict[str, List[str]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write("index\tpreds\n")
        for query_id, pred_ids in predictions.items():
            handle.write(f"{query_id}\t[{', '.join(pred_ids)}]\n")


def main(default_config_path: str) -> None:
    config_path = os.environ.get("SIEVE_CONFIG_PATH", default_config_path)
    config = load_config(config_path)
    dataset_split = _normalize_split(config.get("execution", {}).get("inference_split", "test"))

    data_loader = DataLoader(config)
    preprocessor = Preprocessor(config)

    raw_queries = data_loader.load_queries(dataset_split)
    queries = preprocessor.preprocess_queries_dict(raw_queries, dataset=dataset_split)
    collection = preprocessor.preprocess_collection_text(data_loader.load_collection())
    ground_truth = _build_ground_truth(data_loader, dataset_split)

    components = _build_components(config, collection)
    fallback_component = _build_semantic_fallback(config, collection)
    cross_encoder_reranker = None
    if bool(config.get("cross_encoder", {}).get("enabled", False)):
        cross_encoder_reranker = CrossEncoderReranker(config)
        cross_encoder_reranker.set_collection(collection)
    submission_preparer = None
    if bool(config.get("submission_preparer", {}).get("enabled", False)):
        submission_preparer = SubmissionPreparer(config, filler_component=fallback_component)

    pipeline = SievePipeline(
        components=components,
        fallback_component=fallback_component,
        cross_encoder_reranker=cross_encoder_reranker,
        submission_preparer=submission_preparer,
        config=config,
    )
    predictions = pipeline.process_queries_batch(
        queries=queries,
        collection=collection,
        ground_truth=ground_truth,
        dataset_split=dataset_split,
        raw_queries=raw_queries,
    )

    output_dir = Path(config.get("output", {}).get("predictions_dir", "results"))
    predictions_path = output_dir / str(config.get("output", {}).get("predictions_file", "predictions.tsv"))
    stats_path = output_dir / str(config.get("output", {}).get("stats_file", "statistics.json"))

    _save_predictions(predictions_path, predictions)
    pipeline.processed_queries = predictions
    pipeline.save_statistics(str(stats_path), ground_truth=ground_truth)

    print(json.dumps({"predictions": str(predictions_path), "stats": str(stats_path)}, indent=2))
