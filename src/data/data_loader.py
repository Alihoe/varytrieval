import pandas as pd
import pickle
import json
import copy
from pathlib import Path
from typing import Dict, Any, List
from src.config.config_loader import (
    ALL_DATA_FINE_TUNING_SOURCE,
    SCIWEBDISC_PLUS_DE_FINE_TUNING_SOURCE,
    SCIWEBDISC_TRAINDEVTEST_FINE_TUNING_SOURCE,
    DATASET_PROFILES,
    canonical_negative_profile,
    resolve_query_preprocessing_labels,
)


class DataLoader:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.base_dir = Path(config['data']['base_dir'])
        self.output_dir = Path(config['data']['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        data_cfg = config.get('data', {})
        self.query_file_format = str(data_cfg.get('query_file_format', 'tsv')).strip().lower()
        self.collection_format = str(data_cfg.get('collection_format', 'pickle')).strip().lower()
        self.query_id_field = str(data_cfg.get('query_id_field', 'post_id'))
        self.query_text_source_field = str(data_cfg.get('query_text_source_field', 'tweet_text'))
        self.query_doc_id_field = str(data_cfg.get('query_doc_id_field', 'cord_uid'))
        self.collection_id_field = str(data_cfg.get('collection_id_field', 'cord_uid'))
        self.collection_field_aliases = {
            str(src): str(dst) for src, dst in data_cfg.get('collection_field_aliases', {}).items()
        }

    def _query_file_name(self, dataset: str) -> str:
        query_file_map = {
            'train': self.config['data'].get('train_query_file'),
            'dev': self.config['data'].get('dev_query_file'),
            'test': self.config['data'].get('test_query_file')
        }
        query_file = query_file_map.get(dataset)
        if not query_file:
            raise FileNotFoundError(
                f"Dataset split '{dataset}' is not configured for dataset_profile="
                f"{self.config.get('data', {}).get('dataset_profile', 'custom')}"
            )
        if isinstance(query_file, (list, tuple)):
            candidates = [str(item).strip() for item in query_file if str(item).strip()]
            for candidate in candidates:
                if (self.base_dir / candidate).exists():
                    return candidate
            raise FileNotFoundError(
                f"No query file found for split '{dataset}' in dataset_profile="
                f"{self.config.get('data', {}).get('dataset_profile', 'custom')}. "
                f"Tried: {', '.join(candidates)}"
            )
        return str(query_file)

    def _load_query_df(self, dataset: str) -> pd.DataFrame:
        query_file = self.base_dir / self._query_file_name(dataset)
        if not query_file.exists():
            raise FileNotFoundError(f"Query file not found: {query_file}")

        if self.query_file_format == 'tsv':
            return pd.read_csv(query_file, sep='\t')
        if self.query_file_format == 'json':
            with open(query_file, 'r', encoding='utf-8') as f:
                payload = json.load(f)
            if not isinstance(payload, list):
                raise ValueError(f"Query JSON file must contain a list of rows: {query_file}")
            return pd.DataFrame(payload)
        raise ValueError(f"Unsupported query_file_format: {self.query_file_format}")

    def _normalize_query_df(self, queries_df: pd.DataFrame) -> pd.DataFrame:
        normalized = queries_df.copy()
        rename_map = {}
        if self.query_id_field != 'post_id':
            rename_map[self.query_id_field] = 'post_id'
        if self.query_text_source_field != 'tweet_text':
            rename_map[self.query_text_source_field] = 'tweet_text'
        if self.query_doc_id_field != 'cord_uid':
            rename_map[self.query_doc_id_field] = 'cord_uid'
        if rename_map:
            normalized = normalized.rename(columns=rename_map)
        for id_field in ('post_id', 'cord_uid'):
            if id_field in normalized.columns:
                normalized[id_field] = normalized[id_field].map(
                    lambda value: '' if pd.isna(value) else str(value).strip()
                )
        return normalized

    def _load_collection_df(self) -> pd.DataFrame:
        collection_file = self.base_dir / self.config['data']['collection_file']
        if not collection_file.exists():
            raise FileNotFoundError(f"Collection file not found: {collection_file}")

        if self.collection_format == 'pickle':
            with open(collection_file, 'rb') as f:
                collection_data = pickle.load(f)
            if isinstance(collection_data, pd.DataFrame):
                return collection_data
            if isinstance(collection_data, dict):
                return pd.DataFrame.from_dict(collection_data, orient='index')
            raise ValueError(f"Unsupported collection data type: {type(collection_data)}")
        if self.collection_format == 'json':
            with open(collection_file, 'r', encoding='utf-8') as f:
                payload = json.load(f)
            if not isinstance(payload, list):
                raise ValueError(f"Collection JSON file must contain a list of rows: {collection_file}")
            return pd.DataFrame(payload)
        raise ValueError(f"Unsupported collection_format: {self.collection_format}")

    def _normalize_collection_df(self, collection_df: pd.DataFrame) -> pd.DataFrame:
        normalized = collection_df.copy()
        rename_map = {}
        if self.collection_id_field != 'cord_uid':
            rename_map[self.collection_id_field] = 'cord_uid'
        if rename_map:
            normalized = normalized.rename(columns=rename_map)
        for source_field, target_field in self.collection_field_aliases.items():
            if target_field not in normalized.columns and source_field in normalized.columns:
                normalized[target_field] = normalized[source_field]
        if 'cord_uid' in normalized.columns:
            normalized['cord_uid'] = normalized['cord_uid'].map(
                lambda value: '' if pd.isna(value) else str(value).strip()
            )
        return normalized

    def _prepare_collection_text(self, paper):
        fields = self.config['data_selection']['collection_fields']
        separator = self.config['data_selection']['separator']
        texts = []

        for field in fields:
            if field in paper and paper[field] and str(paper[field]).strip():
                texts.append(str(paper[field]).strip())

        if not texts and self.config['preprocessing'].get('fallback_to_title', True):
            if 'title' in paper and paper['title'] and str(paper['title']).strip():
                texts.append(str(paper['title']).strip())

        if not texts:
            texts.append('')

        return separator.join(texts)

    def load_queries(self, dataset: str = 'dev') -> Dict[str, str]:
        queries_df = self._normalize_query_df(self._load_query_df(dataset))

        query_field = self.config['data_selection']['query_field']
        if 'post_id' not in queries_df.columns or query_field not in queries_df.columns:
            raise ValueError(f"Query file must contain 'post_id' and '{query_field}' columns")

        return dict(zip(queries_df['post_id'], queries_df[query_field]))

    def load_training_data(self, dataset: str = 'train') -> List[Dict]:
        queries_df = self._normalize_query_df(self._load_query_df(dataset))

        query_field = self.config['data_selection']['query_field']
        required_columns = ['post_id', query_field, 'cord_uid']
        for col in required_columns:
            if col not in queries_df.columns:
                raise ValueError(f"Training file must contain '{col}' column")

        return queries_df.to_dict('records')

    @classmethod
    def for_dataset_profile(cls, base_config: Dict[str, Any], dataset_profile: str) -> "DataLoader":
        profile = str(dataset_profile or "").strip().lower()
        if profile not in DATASET_PROFILES:
            supported = ", ".join(sorted(DATASET_PROFILES))
            raise ValueError(
                f"Unsupported dataset profile for fine-tuning data loading: {dataset_profile}. "
                f"Supported profiles: {supported}"
            )
        config = copy.deepcopy(base_config)
        config.setdefault("data", {})
        config["data"].update(DATASET_PROFILES[profile])
        config["data"]["dataset_profile"] = profile
        return cls(config)

    def load_fine_tuning_training_data(self, source_profile: str | None = None) -> List[Dict]:
        profile = str(
            source_profile
            or self.config.get("data", {}).get("dataset_profile", "sciwebdisc")
        ).strip().lower()
        if profile not in {
            ALL_DATA_FINE_TUNING_SOURCE,
            SCIWEBDISC_PLUS_DE_FINE_TUNING_SOURCE,
            SCIWEBDISC_TRAINDEVTEST_FINE_TUNING_SOURCE,
        }:
            return self.load_training_data("train")

        combined_rows: List[Dict] = []
        if profile == ALL_DATA_FINE_TUNING_SOURCE:
            source_splits = [
                ("sciwebdisc", "train"),
                ("sciwebdisc", "dev"),
                ("sciweb2026_en", "train"),
                ("sciweb2026_de", "train"),
                ("sciweb2026_fr", "train"),
            ]
        elif profile == SCIWEBDISC_TRAINDEVTEST_FINE_TUNING_SOURCE:
            source_splits = [
                ("sciwebdisc", "train"),
                ("sciwebdisc", "dev"),
                ("sciwebdisc", "test"),
            ]
        else:
            source_splits = [
                ("sciwebdisc", "train"),
                ("sciweb2026_de", "train"),
            ]
        for dataset_profile, split in source_splits:
            loader = self.for_dataset_profile(self.config, dataset_profile)
            combined_rows.extend(loader.load_training_data(split))
        return combined_rows

    def load_collection(self) -> List[Dict]:
        collection_df = self._normalize_collection_df(self._load_collection_df())

        required_columns = ['cord_uid'] + self.config['data_selection']['collection_fields']
        missing_columns = [col for col in required_columns if col not in collection_df.columns]

        if missing_columns:
            raise ValueError(f"Collection file missing required columns: {missing_columns}")

        collection_records = collection_df.to_dict('records')

        for paper in collection_records:
            paper['combined_text'] = self._prepare_collection_text(paper)

        return collection_records

    def load_hard_triplets(self, model_name: str, data_source: str) -> List[Dict]:
        triplets_path = next(
            (path for path in self.get_hard_triplets_candidate_paths(model_name, data_source) if path.exists()),
            self.get_hard_triplets_path(model_name, data_source),
        )
        if not triplets_path.exists():
            return []
        df = pd.read_csv(triplets_path, sep='\t')
        if {'query_text', 'gold_doc_text', 'best_false_doc_text'}.issubset(set(df.columns)):
            df = df.rename(
                columns={
                    'gold_doc_text': 'pos_text',
                    'best_false_doc_text': 'neg1_text',
                }
            )
        if 'is_hard_case' in df.columns:
            df = df[df['is_hard_case'] == True]
        return df.to_dict('records')

    def load_fine_tuning_hard_triplets(
        self,
        model_name: str,
        data_source: str,
        source_profile: str | None = None,
    ) -> List[Dict]:
        profile = str(
            source_profile
            or self.config.get("data", {}).get("dataset_profile", "sciwebdisc")
        ).strip().lower()
        if profile not in {
            ALL_DATA_FINE_TUNING_SOURCE,
            SCIWEBDISC_PLUS_DE_FINE_TUNING_SOURCE,
            SCIWEBDISC_TRAINDEVTEST_FINE_TUNING_SOURCE,
        }:
            return self.load_hard_triplets(model_name, data_source)

        combined_rows: List[Dict] = []
        seen_keys = set()
        if profile == ALL_DATA_FINE_TUNING_SOURCE:
            dataset_profiles = ("sciwebdisc", "sciweb2026_en")
        elif profile == SCIWEBDISC_TRAINDEVTEST_FINE_TUNING_SOURCE:
            dataset_profiles = ("sciwebdisc",)
        else:
            dataset_profiles = ("sciwebdisc", "sciweb2026_de")
        for dataset_profile in dataset_profiles:
            loader = self.for_dataset_profile(self.config, dataset_profile)
            for row in loader.load_hard_triplets(model_name, data_source):
                key = (
                    str(row.get("query_id", "")).strip(),
                    str(row.get("query_text", "")).strip(),
                    str(row.get("pos_id", "")).strip(),
                    str(row.get("pos_text", "")).strip(),
                )
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                combined_rows.append(row)
        return combined_rows

    def get_hard_triplets_path(self, model_name: str, data_source: str) -> Path:
        return self.get_hard_triplets_candidate_paths(model_name, data_source)[0]

    def get_hard_triplets_candidate_paths(self, model_name: str, data_source: str) -> List[Path]:
        preprocessing = self.config.get("preprocessing", {})
        labels = []
        if bool(preprocessing.get("normalization", {}).get("enabled", False)):
            labels.append("norm")
        labels.extend(resolve_query_preprocessing_labels(self.config))
        suffix = f"__{'_'.join(labels)}" if labels else ""
        profile = canonical_negative_profile(data_source)
        alias_map = {
            "none": ["none", "normal"],
            "one": ["one", "one_neg"],
            "five": ["five", "hard", "five_negatives"],
            "ten": ["ten", "10", "ten_negatives"],
            "fifteen_hard": ["fifteen_hard", "15", "fifteen-hard"],
        }
        return [
            self.base_dir / 'hard' / f"{model_name.replace('/', '_')}_{alias}{suffix}.tsv"
            for alias in alias_map[profile]
        ]

    def save_hard_triplets(self, model_name: str, data_source: str, rows: List[Dict]) -> Path:
        out_path = self.get_hard_triplets_path(model_name, data_source)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_path, sep='\t', index=False)
        return out_path
