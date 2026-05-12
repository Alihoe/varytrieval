import pickle
from pathlib import Path
from typing import Dict, Any, List
import requests
import time
import gzip
import pandas as pd
import re
import json
import hashlib
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Preprocessor:
    TRANSLATEGEMMA_LANGUAGE_CODES = {
        "english": "en",
        "french": "fr",
        "german": "de",
    }

    CONTRACTION_PATTERNS = [
        (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
        (re.compile(r"\bcan't\b", re.IGNORECASE), "cannot"),
        (re.compile(r"\bshan't\b", re.IGNORECASE), "shall not"),
        (re.compile(r"\bain't\b", re.IGNORECASE), "is not"),
        (re.compile(r"\baren't\b", re.IGNORECASE), "are not"),
        (re.compile(r"\bisn't\b", re.IGNORECASE), "is not"),
        (re.compile(r"\bwasn't\b", re.IGNORECASE), "was not"),
        (re.compile(r"\bweren't\b", re.IGNORECASE), "were not"),
        (re.compile(r"\bhaven't\b", re.IGNORECASE), "have not"),
        (re.compile(r"\bhasn't\b", re.IGNORECASE), "has not"),
        (re.compile(r"\bhadn't\b", re.IGNORECASE), "had not"),
        (re.compile(r"\bdon't\b", re.IGNORECASE), "do not"),
        (re.compile(r"\bdoesn't\b", re.IGNORECASE), "does not"),
        (re.compile(r"\bdidn't\b", re.IGNORECASE), "did not"),
        (re.compile(r"\bshouldn't\b", re.IGNORECASE), "should not"),
        (re.compile(r"\bwouldn't\b", re.IGNORECASE), "would not"),
        (re.compile(r"\bcouldn't\b", re.IGNORECASE), "could not"),
        (re.compile(r"\bmustn't\b", re.IGNORECASE), "must not"),
        (re.compile(r"\bneedn't\b", re.IGNORECASE), "need not"),
        (re.compile(r"\bmightn't\b", re.IGNORECASE), "might not"),
        (re.compile(r"\bn't\b", re.IGNORECASE), " not"),
        (re.compile(r"\bi'm\b", re.IGNORECASE), "i am"),
        (re.compile(r"\byou're\b", re.IGNORECASE), "you are"),
        (re.compile(r"\bwe're\b", re.IGNORECASE), "we are"),
        (re.compile(r"\bthey're\b", re.IGNORECASE), "they are"),
        (re.compile(r"\bhe's\b", re.IGNORECASE), "he is"),
        (re.compile(r"\bshe's\b", re.IGNORECASE), "she is"),
        (re.compile(r"\bit's\b", re.IGNORECASE), "it is"),
        (re.compile(r"\bthat's\b", re.IGNORECASE), "that is"),
        (re.compile(r"\bthere's\b", re.IGNORECASE), "there is"),
        (re.compile(r"\bhere's\b", re.IGNORECASE), "here is"),
        (re.compile(r"\bwhat's\b", re.IGNORECASE), "what is"),
        (re.compile(r"\bwho's\b", re.IGNORECASE), "who is"),
        (re.compile(r"\blet's\b", re.IGNORECASE), "let us"),
        (re.compile(r"\bi've\b", re.IGNORECASE), "i have"),
        (re.compile(r"\byou've\b", re.IGNORECASE), "you have"),
        (re.compile(r"\bwe've\b", re.IGNORECASE), "we have"),
        (re.compile(r"\bthey've\b", re.IGNORECASE), "they have"),
        (re.compile(r"\bi'll\b", re.IGNORECASE), "i will"),
        (re.compile(r"\byou'll\b", re.IGNORECASE), "you will"),
        (re.compile(r"\bhe'll\b", re.IGNORECASE), "he will"),
        (re.compile(r"\bshe'll\b", re.IGNORECASE), "she will"),
        (re.compile(r"\bwe'll\b", re.IGNORECASE), "we will"),
        (re.compile(r"\bthey'll\b", re.IGNORECASE), "they will"),
        (re.compile(r"\bit'll\b", re.IGNORECASE), "it will"),
        (re.compile(r"\bi'd\b", re.IGNORECASE), "i would"),
        (re.compile(r"\byou'd\b", re.IGNORECASE), "you would"),
        (re.compile(r"\bhe'd\b", re.IGNORECASE), "he would"),
        (re.compile(r"\bshe'd\b", re.IGNORECASE), "she would"),
        (re.compile(r"\bwe'd\b", re.IGNORECASE), "we would"),
        (re.compile(r"\bthey'd\b", re.IGNORECASE), "they would"),
    ]

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        dataset_name = Path(config['data']['base_dir']).name
        self.dataset_name = dataset_name
        self.dataset_profile = str(config.get('data', {}).get('dataset_profile', '')).strip().lower()
        data_selection_config = config.get('data_selection', {})
        collection_fields = data_selection_config.get('collection_fields', ['title', 'abstract'])
        self.query_field = data_selection_config.get('query_field', 'tweet_text')
        fields_name = "_".join(collection_fields)
        preprocessing_config = config.get('preprocessing', {})
        normalization_enabled = preprocessing_config.get('normalization', {}).get('enabled', False)
        norm_suffix = "_norm" if normalization_enabled else ""
        summarization_config = preprocessing_config.get('summarization', {})
        summarization_enabled = summarization_config.get('enabled', False)
        if summarization_enabled and normalization_enabled:
            raise ValueError(
                "Invalid preprocessing config: summarization is enabled, so normalization must be disabled."
            )
        sentences = summarization_config.get('sentences', 2)
        sum_suffix = f"_sum{sentences}" if summarization_enabled else ""
        self.summaries_root = PROJECT_ROOT / 'cache' / 'summaries' / dataset_name / fields_name
        self.cache_dir = self.summaries_root / f"{norm_suffix}{sum_suffix}".strip('_')
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.temp_cache_dir = self.cache_dir / "temp"
        self.temp_cache_dir.mkdir(parents=True, exist_ok=True)
        self.final_cache_file = self.cache_dir / "summaries.pkl.gz"
        self.normalization_enabled = normalization_enabled
        self.summarization_enabled = summarization_enabled
        self.sentences = sentences
        self.collection_fields = collection_fields
        query_preprocessing = preprocessing_config.get('query_preprocessing', {})
        self.query_strip_artifacts_enabled = bool(
            query_preprocessing.get('strip_tweet_artifacts', {}).get('enabled', False)
        )
        self.query_expand_contractions_enabled = bool(
            query_preprocessing.get('expand_contractions', {}).get('enabled', False)
        )
        translation_config = query_preprocessing.get('translation', {})
        self.query_translation_enabled = bool(translation_config.get('enabled', False))
        self.translation_provider = str(translation_config.get('provider', 'ollama')).strip().lower()
        self.translation_model = str(translation_config.get('model', 'llama3.2:3b'))
        self.translation_apply_splits = {
            self._dataset_key(split)
            for split in translation_config.get('apply_splits', ['dev'])
        }
        self.translation_cache_translations = bool(
            translation_config.get('cache_translations', True)
        )
        self.translation_save_tsv = bool(translation_config.get('save_tsv', True))
        self.translation_max_retries = int(translation_config.get('max_retries', 2))
        rules = translation_config.get('rules', {})
        self.translation_rules: Dict[str, Dict[str, Any]] = rules if isinstance(rules, dict) else {}
        emotionality_rewrite_config = query_preprocessing.get('emotionality_rewrite', {})
        self.query_emotionality_rewrite_enabled = bool(
            emotionality_rewrite_config.get('enabled', False)
        )
        self.query_document_normalization_enabled = bool(
            query_preprocessing.get('normalize', {}).get('enabled', False)
        )
        self.emotionality_rewrite_config = emotionality_rewrite_config
        self.emotion_detector_model_id = str(
            emotionality_rewrite_config.get('detector_model', 'distilbert-base-uncased-finetuned-sst-2-english')
        )
        self.emotionality_threshold_mode = str(
            emotionality_rewrite_config.get('threshold_mode', 'train_quantile')
        ).strip().lower()
        self.emotionality_threshold_quantile = float(
            emotionality_rewrite_config.get('threshold_quantile', 0.5)
        )
        self.emotionality_threshold_value = emotionality_rewrite_config.get('threshold_value')
        self.emotionality_provider = str(
            emotionality_rewrite_config.get('provider', 'ollama')
        ).strip().lower()
        self.emotionality_rewrite_model = str(
            emotionality_rewrite_config.get('model', 'llama3.2:3b')
        )
        self.emotionality_prompt_version = str(
            emotionality_rewrite_config.get('prompt_version', 'v1')
        )
        self.emotionality_rewrite_apply_splits = {
            self._dataset_key(split)
            for split in emotionality_rewrite_config.get('apply_splits', ['dev', 'test'])
        }
        self.emotionality_rewrite_max_retries = int(
            emotionality_rewrite_config.get('max_retries', 3)
        )
        self.emotionality_cache_rewrites = bool(
            emotionality_rewrite_config.get('cache_rewrites', True)
        )
        self.emotionality_save_tsv = bool(
            emotionality_rewrite_config.get('save_tsv', True)
        )
        self._emotion_tokenizer = None
        self._emotion_model = None
        self._emotion_score_caches: Dict[str, Dict[str, float]] = {}
        self._translation_cache_payloads: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._translation_cache_tables: Dict[str, pd.DataFrame] = {}
        self._rewrite_cache_payloads: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._rewrite_cache_tables: Dict[str, pd.DataFrame] = {}
        self._threshold_cache_value: float | None = None
        self.query_file_map = {
            'train': self._resolve_query_path(config['data'].get('train_query_file')),
            'dev': self._resolve_query_path(config['data'].get('dev_query_file')),
            'test': self._resolve_query_path(config['data'].get('test_query_file')),
        }
        self.query_file_format = str(config['data'].get('query_file_format', 'tsv')).strip().lower()
        self.query_id_field = str(config['data'].get('query_id_field', 'post_id'))
        self.query_text_source_field = str(config['data'].get('query_text_source_field', self.query_field))
        self.query_doc_id_field = str(config['data'].get('query_doc_id_field', 'cord_uid'))
        self.query_preprocessing_cache_root = (
            PROJECT_ROOT / 'cache' / 'query_preprocessing' / dataset_name / self.query_field
        )
        self.summary_cache = self._load_summary_cache()
        self.summaries_tsv_file = self.cache_dir / "summaries.tsv"
        self.summaries_df = self._load_summaries_tsv()

    def _load_summaries_tsv(self) -> pd.DataFrame:
        if self.summaries_tsv_file.exists():
            try:
                return pd.read_csv(self.summaries_tsv_file, sep='\t')
            except:
                return pd.DataFrame(columns=['cord_uid', 'summary'])
        return pd.DataFrame(columns=['cord_uid', 'summary'])

    def _append_summary_to_tsv(self, cord_uid: str, summary: str):
        new_row = {'cord_uid': cord_uid, 'summary': summary}
        existing_index = self.summaries_df[self.summaries_df['cord_uid'] == cord_uid].index
        if not existing_index.empty:
            self.summaries_df.loc[existing_index[0]] = new_row
        else:
            self.summaries_df = pd.concat([self.summaries_df, pd.DataFrame([new_row])], ignore_index=True)
        self.summaries_df.to_csv(self.summaries_tsv_file, sep='\t', index=False)

    def _load_summary_cache(self) -> Dict[str, str]:
        merged: Dict[str, str] = {}
        for cache_dir in self._candidate_cache_dirs():
            loaded = self._load_cache_from_dir(cache_dir)
            for key, value in loaded.items():
                merged.setdefault(str(key), value)
        return merged

    def _candidate_cache_dirs(self):
        candidates = [self.cache_dir]
        if self.summarization_enabled and not self.normalization_enabled:
            legacy_norm = self.summaries_root / f"norm_sum{self.sentences}"
            if legacy_norm != self.cache_dir:
                candidates.append(legacy_norm)
        return candidates

    def _load_cache_from_dir(self, cache_dir: Path) -> Dict[str, str]:
        final_cache_file = cache_dir / "summaries.pkl.gz"
        if final_cache_file.exists():
            try:
                with gzip.open(final_cache_file, 'rb') as f:
                    loaded = pickle.load(f)
                return {str(k): v for k, v in loaded.items()}
            except:
                pass
        return self._load_temp_cache(cache_dir / "temp")

    def _load_temp_cache(self, temp_cache_dir: Path) -> Dict[str, str]:
        temp_cache = {}
        if temp_cache_dir.exists():
            for temp_file in temp_cache_dir.glob("*.pkl"):
                try:
                    with open(temp_file, 'rb') as f:
                        loaded = pickle.load(f)
                        temp_cache.update({str(k): v for k, v in loaded.items()})
                except:
                    continue
        return temp_cache

    def _save_temp_cache(self, cord_uid: str, summary: str):
        temp_file = self.temp_cache_dir / f"{cord_uid}.pkl"
        with open(temp_file, 'wb') as f:
            pickle.dump({cord_uid: summary}, f)

    def _save_final_cache(self):
        with gzip.open(self.final_cache_file, 'wb') as f:
            pickle.dump(self.summary_cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        import shutil
        if self.temp_cache_dir.exists():
            shutil.rmtree(self.temp_cache_dir)

    def _normalize_text(self, text: str) -> str:
        if not text:
            return ""
        text = text.lower()
        text = ' '.join(text.split())
        return text

    def _slug(self, value: str) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value))

    def _cache_fingerprint(self, path: Path) -> str:
        st = path.stat()
        payload = f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}"
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

    def _hash_text(self, text: str) -> str:
        return hashlib.sha1(str(text).encode("utf-8")).hexdigest()[:16]

    def _dataset_key(self, dataset: str | None) -> str:
        value = str(dataset or "unknown").strip().lower()
        if value == "val":
            return "dev"
        return value or "unknown"

    def _resolve_query_path(self, file_name: str | None) -> Path | None:
        if not file_name:
            return None
        return Path(self.config['data']['base_dir']) / str(file_name)

    def _query_file_for_dataset(self, dataset: str | None) -> Path | None:
        dataset_key = self._dataset_key(dataset)
        path = self.query_file_map.get(dataset_key)
        if path is None or not path.exists():
            return None
        return path

    def _load_query_dataframe(self, dataset: str | None) -> pd.DataFrame:
        query_file = self._query_file_for_dataset(dataset)
        if query_file is None:
            raise FileNotFoundError(f"Query file for split '{self._dataset_key(dataset)}' is not configured.")
        if self.query_file_format == 'tsv':
            df = pd.read_csv(query_file, sep='\t')
        elif self.query_file_format == 'json':
            with open(query_file, 'r', encoding='utf-8') as f:
                payload = json.load(f)
            if not isinstance(payload, list):
                raise ValueError(f"Query JSON file must contain a list of rows: {query_file}")
            df = pd.DataFrame(payload)
        else:
            raise ValueError(f"Unsupported query_file_format: {self.query_file_format}")

        rename_map = {}
        if self.query_id_field != 'post_id':
            rename_map[self.query_id_field] = 'post_id'
        if self.query_text_source_field != self.query_field:
            rename_map[self.query_text_source_field] = self.query_field
        if self.query_doc_id_field != 'cord_uid':
            rename_map[self.query_doc_id_field] = 'cord_uid'
        if rename_map:
            df = df.rename(columns=rename_map)
        return df

    def _should_apply_emotionality_rewrite(self, dataset: str | None) -> bool:
        if not self.query_emotionality_rewrite_enabled:
            return False
        return self._dataset_key(dataset) in self.emotionality_rewrite_apply_splits

    def _resolve_translation_languages(self) -> tuple[str | None, str | None]:
        rules = self.translation_rules or {}
        profile = self.dataset_profile
        rule: Dict[str, Any] | None = None
        if isinstance(rules.get(profile), dict):
            rule = rules.get(profile)
        elif isinstance(rules.get("default"), dict):
            rule = rules.get("default")
        elif not rules:
            # Convenience defaults for the SciWeb2026 language profiles.
            if profile.endswith("_de"):
                return "german", "english"
            if profile.endswith("_fr"):
                return "french", "german"
        if not rule:
            return None, None
        source = str(rule.get("source_lang") or rule.get("source_language") or "").strip()
        target = str(rule.get("target_lang") or rule.get("target_language") or "").strip()
        if not source or not target:
            return None, None
        return source, target

    def _should_apply_translation(self, dataset: str | None) -> bool:
        if not self.query_translation_enabled:
            return False
        if self._dataset_key(dataset) not in self.translation_apply_splits:
            return False
        source, target = self._resolve_translation_languages()
        return bool(source and target)

    def _translation_cache_name_parts(self, dataset: str | None) -> Dict[str, str]:
        dataset_key = self._dataset_key(dataset)
        query_file = self._query_file_for_dataset(dataset_key)
        query_fp = self._cache_fingerprint(query_file) if query_file else "adhoc"
        source, target = self._resolve_translation_languages()
        return {
            "split": dataset_key,
            "field": self._slug(self.query_field),
            "profile": self._slug(self.dataset_profile or "unknown"),
            "provider": self._slug(self.translation_provider or "ollama"),
            "model": self._slug(self.translation_model or "unknown"),
            "source": self._slug(source or "unknown"),
            "target": self._slug(target or "unknown"),
            "qfp": query_fp,
        }

    def _translation_cache_dir(self, dataset: str | None) -> Path:
        parts = self._translation_cache_name_parts(dataset)
        name = (
            f"split={parts['split']}__field={parts['field']}__profile={parts['profile']}__"
            f"src={parts['source']}__tgt={parts['target']}__provider={parts['provider']}__"
            f"model={parts['model']}__qfp={parts['qfp']}"
        )
        return self.query_preprocessing_cache_root / "translation" / name

    def _translation_final_cache_file(self, dataset: str | None) -> Path:
        return self._translation_cache_dir(dataset) / "translations.pkl.gz"

    def _translation_temp_cache_dir(self, dataset: str | None) -> Path:
        return self._translation_cache_dir(dataset) / "temp"

    def _translation_tsv_file(self, dataset: str | None) -> Path:
        return self._translation_cache_dir(dataset) / "translations.tsv"

    def _load_translation_cache(self, dataset: str | None) -> Dict[str, Dict[str, Any]]:
        dataset_key = self._dataset_key(dataset)
        cached = self._translation_cache_payloads.get(dataset_key)
        if cached is not None:
            return cached
        payload: Dict[str, Dict[str, Any]] = {}
        final_cache_file = self._translation_final_cache_file(dataset_key)
        if final_cache_file.exists():
            try:
                with gzip.open(final_cache_file, 'rb') as f:
                    loaded = pickle.load(f)
                payload = {str(k): dict(v) for k, v in loaded.items()}
            except Exception:
                payload = {}
        if not payload:
            temp_dir = self._translation_temp_cache_dir(dataset_key)
            if temp_dir.exists():
                for temp_file in temp_dir.glob("*.pkl"):
                    try:
                        with open(temp_file, 'rb') as f:
                            loaded = pickle.load(f)
                        for key, value in loaded.items():
                            payload[str(key)] = dict(value)
                    except Exception:
                        continue
        self._translation_cache_payloads[dataset_key] = payload
        return payload

    def _save_translation_temp_cache(self, dataset: str | None, query: str, payload: Dict[str, Any]) -> None:
        dataset_key = self._dataset_key(dataset)
        if not self.translation_cache_translations:
            return
        temp_dir = self._translation_temp_cache_dir(dataset_key)
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_file = temp_dir / f"{self._hash_text(query)}.pkl"
        with open(temp_file, 'wb') as f:
            pickle.dump({query: payload}, f, protocol=pickle.HIGHEST_PROTOCOL)

    def _save_translation_final_cache(self, dataset: str | None) -> None:
        dataset_key = self._dataset_key(dataset)
        if not self.translation_cache_translations:
            return
        cache_dir = self._translation_cache_dir(dataset_key)
        cache_dir.mkdir(parents=True, exist_ok=True)
        final_file = self._translation_final_cache_file(dataset_key)
        with gzip.open(final_file, 'wb') as f:
            pickle.dump(self._translation_cache_payloads.get(dataset_key, {}), f, protocol=pickle.HIGHEST_PROTOCOL)
        import shutil
        temp_dir = self._translation_temp_cache_dir(dataset_key)
        if temp_dir.exists():
            shutil.rmtree(temp_dir)

    def _load_translation_tsv(self, dataset: str | None) -> pd.DataFrame:
        dataset_key = self._dataset_key(dataset)
        cached = self._translation_cache_tables.get(dataset_key)
        if cached is not None:
            return cached
        path = self._translation_tsv_file(dataset_key)
        if path.exists():
            try:
                df = pd.read_csv(path, sep='\t')
                self._translation_cache_tables[dataset_key] = df
                return df
            except Exception:
                pass
        df = pd.DataFrame(
            columns=[
                'original_query',
                'translated_query',
                'source_language',
                'target_language',
                'provider',
                'model',
                'translated',
            ]
        )
        self._translation_cache_tables[dataset_key] = df
        return df

    def _append_translation_to_tsv(self, dataset: str | None, payload: Dict[str, Any]) -> None:
        if not self.translation_save_tsv:
            return
        dataset_key = self._dataset_key(dataset)
        cache_dir = self._translation_cache_dir(dataset_key)
        cache_dir.mkdir(parents=True, exist_ok=True)
        df = self._load_translation_tsv(dataset_key)
        new_row = {
            'original_query': payload.get('original_query', ''),
            'translated_query': payload.get('translated_query', ''),
            'source_language': payload.get('source_language', ''),
            'target_language': payload.get('target_language', ''),
            'provider': payload.get('provider', ''),
            'model': payload.get('model', ''),
            'translated': bool(payload.get('translated', False)),
        }
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        self._translation_cache_tables[dataset_key] = df
        df.to_csv(self._translation_tsv_file(dataset_key), sep='\t', index=False)

    def _translation_prompt(self, query: str, source_language: str, target_language: str, attempt: int = 0) -> str:
        model_name = str(self.translation_model or "").strip().lower()
        source_clean = str(source_language or "").strip()
        target_clean = str(target_language or "").strip()
        if model_name.startswith("translategemma"):
            source_code = self.TRANSLATEGEMMA_LANGUAGE_CODES.get(source_clean.lower(), source_clean.lower())
            target_code = self.TRANSLATEGEMMA_LANGUAGE_CODES.get(target_clean.lower(), target_clean.lower())
            # Match the model's documented prompt contract as closely as possible.
            return (
                f"You are a professional {source_clean} ({source_code}) to {target_clean} ({target_code}) translator. "
                f"Your goal is to accurately convey the meaning and nuances of the original {source_clean} text while "
                f"adhering to {target_clean} grammar and vocabulary.\n"
                f"Produce only the {target_clean} translation, without any additional explanations or commentary. "
                f"Please translate the following {source_clean} text into {target_clean}:\n\n\n"
                f"{query}"
            )
        reminder = (
            "\nReminder: output ONLY the translated text. Do not add labels like "
            "\"Translation:\", \"Here is the translation:\", and do not add any commentary.\n"
            if attempt > 0
            else ""
        )
        return (
            f"Translate from {source_language} to {target_language}.\n"
            "Hard requirements:\n"
            "1. Output a single line.\n"
            "2. Output only the translation.\n"
            "3. Preserve URLs, @mentions, hashtags, numbers, and punctuation.\n"
            "4. Do not invent details not present in the input.\n"
            f"{reminder}\n"
            "Text:\n"
            f"{query}\n"
        )

    def _generate_translation_candidate(self, prompt: str) -> str:
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={
                'model': self.translation_model,
                'prompt': prompt,
                'stream': False,
            },
            timeout=120,
        )
        response.raise_for_status()
        result = response.json()
        translated = result.get('response')
        if not isinstance(translated, str) or not translated.strip():
            return ""
        return ' '.join(translated.strip().split())

    def _looks_like_translation_meta_output(self, text: str) -> bool:
        """
        Detects common LLM "wrapper" / meta output for translations, e.g.
        'Here is the translation: ...' or 'Translation: ...'.

        We intentionally bias toward catching meta preambles near the beginning of the output,
        to reduce false-positives for legitimate content that happens to mention "translation".
        """
        value = ' '.join(str(text or "").strip().split()).lower()
        if not value:
            return False

        # High-confidence meta phrasing anywhere in the output.
        if re.search(r"\bhere\s+is\s+the\s+translation\b", value) or re.search(r"\bhere\s+is\s+your\s+translation\b", value):
            return True
        if re.search(r"\bhier\s+ist\s+die\s+übersetzung\b", value):
            return True

        # Strip leading wrappers like quotes or brackets so prefix checks still work.
        value_stripped = re.sub(r"^[\s\"'`([{<]+", "", value)
        head = value_stripped[:160]

        meta_prefixes = [
            "translation:",
            "translated text:",
            "translated:",
            "here is the translation",
            "here's the translation",
            "here is your translation",
            "here's your translation",
            "the translation is",
            "this is the translation",
            "english translation:",
            "german translation:",
            "french translation:",
            "spanish translation:",
            "italian translation:",
            "übersetzung:",
            "hier ist die übersetzung",
        ]
        if any(head.startswith(p) for p in meta_prefixes):
            return True

        # Catch variants like: "Here is the translation: \"...\"" where the "translation" token
        # appears early and is used as a label.
        if re.search(r"\btranslation\b", head) and re.search(r"\btranslation\b\s*[:\-]", head):
            return True
        if re.search(r"\b(translation|übersetzung)\b", head) and re.search(r"\bhere\b|\bhier\b", head):
            return True

        return False

    def _is_valid_translation(self, candidate: str) -> bool:
        text = ' '.join(str(candidate or "").strip().split())
        if not text:
            return False
        if "\n" in text:
            return False
        if self._looks_like_refusal(text):
            return False
        if self._looks_like_meta_output(text):
            return False
        if self._looks_like_translation_meta_output(text):
            return False
        return True

    def _translate_with_ollama(self, query: str, source_language: str, target_language: str) -> str:
        max_retries = max(0, int(self.translation_max_retries))
        last_candidate = ""
        for attempt in range(0, max_retries + 1):
            prompt = self._translation_prompt(query, source_language, target_language, attempt=attempt)
            candidate = self._generate_translation_candidate(prompt)
            if self._is_valid_translation(candidate):
                return candidate
            if candidate:
                last_candidate = candidate
        if last_candidate and not self._looks_like_refusal(last_candidate) and not self._looks_like_meta_output(last_candidate):
            # Avoid returning obvious translation "wrapper" text when retries are exhausted.
            if not self._looks_like_translation_meta_output(last_candidate):
                return last_candidate
        return query

    def _translate_queries_if_needed(self, queries: List[str], dataset: str | None) -> List[str]:
        dataset_key = self._dataset_key(dataset)
        if not self._should_apply_translation(dataset_key):
            return queries
        source, target = self._resolve_translation_languages()
        if not source or not target:
            return queries
        cache = self._load_translation_cache(dataset_key)
        translated: List[str] = list(queries)
        needs_translation: List[tuple[int, str]] = []
        cache_hits = 0
        for idx, query in enumerate(queries):
            cached = cache.get(query)
            if cached is not None:
                translated[idx] = str(cached.get('translated_query', query))
                cache_hits += 1
            else:
                needs_translation.append((idx, query))

        if not needs_translation:
            return translated

        print(f"Translating {len(needs_translation)} queries ({source} -> {target}). Cache hits: {cache_hits}")
        start_time = time.time()
        new_translations = 0
        for i, (idx, query) in enumerate(needs_translation, start=1):
            if self.translation_provider != 'ollama':
                raise ValueError(f"Unsupported translation provider: {self.translation_provider}")
            translated_query = self._translate_with_ollama(query, source, target)
            translated[idx] = translated_query
            payload = {
                'original_query': query,
                'translated_query': translated_query,
                'source_language': source,
                'target_language': target,
                'provider': self.translation_provider,
                'model': self.translation_model,
                'translated': True,
            }
            if self.translation_cache_translations:
                cache[query] = payload
                self._translation_cache_payloads[dataset_key] = cache
                self._save_translation_temp_cache(dataset_key, query, payload)
                self._append_translation_to_tsv(dataset_key, payload)
            new_translations += 1
            if i % 25 == 0 or i == len(needs_translation):
                elapsed = time.time() - start_time
                avg = elapsed / i
                remaining = len(needs_translation) - i
                eta = remaining * avg
                print(f"Translated {i}/{len(needs_translation)} | Avg: {avg:.2f}s | ETA: {eta:.1f}s")

        if self.translation_cache_translations:
            self._save_translation_final_cache(dataset_key)
        print(f"Translation completed: {new_translations} new translations")
        return translated

    def _emotion_cache_file(self, dataset: str | None) -> Path:
        dataset_key = self._dataset_key(dataset)
        query_file = self._query_file_for_dataset(dataset_key)
        query_fp = self._cache_fingerprint(query_file) if query_file else "adhoc"
        model_slug = self._slug(self.emotion_detector_model_id)
        return (
            self.query_preprocessing_cache_root
            / "emotionality"
            / f"split={dataset_key}__field={self._slug(self.query_field)}__model={model_slug}__qfp={query_fp}.pkl.gz"
        )

    def _load_emotion_score_cache(self, dataset: str | None) -> Dict[str, float]:
        dataset_key = self._dataset_key(dataset)
        cached = self._emotion_score_caches.get(dataset_key)
        if cached is not None:
            return cached
        path = self._emotion_cache_file(dataset_key)
        scores: Dict[str, float] = {}
        if path.exists():
            try:
                with gzip.open(path, 'rb') as f:
                    payload = pickle.load(f)
                scores = dict(payload.get("scores", {}))
            except Exception:
                scores = {}
        self._emotion_score_caches[dataset_key] = scores
        return scores

    def _save_emotion_score_cache(self, dataset: str | None) -> None:
        dataset_key = self._dataset_key(dataset)
        path = self._emotion_cache_file(dataset_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": self.dataset_name,
            "split": dataset_key,
            "query_field": self.query_field,
            "model_id": self.emotion_detector_model_id,
            "scores": self._emotion_score_caches.get(dataset_key, {}),
        }
        with gzip.open(path, 'wb') as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    def _load_emotion_model(self) -> None:
        if self._emotion_model is not None and self._emotion_tokenizer is not None:
            return
        self._emotion_tokenizer = AutoTokenizer.from_pretrained(
            self.emotion_detector_model_id,
            local_files_only=True,
        )
        self._emotion_model = AutoModelForSequenceClassification.from_pretrained(
            self.emotion_detector_model_id,
            local_files_only=True,
        )
        self._emotion_model.eval()

    def _score_query_emotionality_batch(self, texts: List[str], dataset: str | None) -> List[float]:
        dataset_key = self._dataset_key(dataset)
        score_cache = self._load_emotion_score_cache(dataset_key)
        normalized_texts = [str(text or "") for text in texts]
        missing = sorted({text for text in normalized_texts if text not in score_cache})
        if missing:
            self._load_emotion_model()
            assert self._emotion_tokenizer is not None
            assert self._emotion_model is not None
            pos_idx = int(self._emotion_model.config.label2id.get("POSITIVE", 1))
            batch_size = 64
            with torch.no_grad():
                for start in range(0, len(missing), batch_size):
                    batch = missing[start:start + batch_size]
                    enc = self._emotion_tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=256,
                        return_tensors="pt",
                    )
                    logits = self._emotion_model(**enc).logits
                    probs = torch.softmax(logits, dim=-1)[:, pos_idx]
                    scores = torch.abs((probs * 2.0) - 1.0).tolist()
                    for text, score in zip(batch, scores):
                        score_cache[text] = float(score)
            self._emotion_score_caches[dataset_key] = score_cache
            self._save_emotion_score_cache(dataset_key)
        return [float(score_cache.get(text, 0.0)) for text in normalized_texts]

    def _threshold_cache_file(self) -> Path:
        train_file = self._query_file_for_dataset('train')
        train_fp = self._cache_fingerprint(train_file) if train_file else "none"
        mode = self.emotionality_threshold_mode
        if mode == "fixed":
            threshold_part = f"value={float(self.emotionality_threshold_value or 0.0):.6f}"
        else:
            threshold_part = f"quantile={float(self.emotionality_threshold_quantile):.6f}"
        return (
            self.query_preprocessing_cache_root
            / "emotionality_thresholds"
            / (
                f"field={self._slug(self.query_field)}__model={self._slug(self.emotion_detector_model_id)}__"
                f"mode={self._slug(mode)}__{threshold_part}__train_qfp={train_fp}.json"
            )
        )

    def _resolve_emotionality_threshold(self) -> float:
        if self._threshold_cache_value is not None:
            return self._threshold_cache_value
        if self.emotionality_threshold_mode == "fixed":
            self._threshold_cache_value = float(self.emotionality_threshold_value or 0.0)
            return self._threshold_cache_value
        path = self._threshold_cache_file()
        if path.exists():
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    payload = json.load(f)
                self._threshold_cache_value = float(payload.get("threshold", 0.0))
                return self._threshold_cache_value
            except Exception:
                pass
        train_file = self._query_file_for_dataset('train')
        if train_file is None:
            raise FileNotFoundError("Training query file is required to compute emotionality threshold.")
        train_df = self._load_query_dataframe('train')
        if self.query_field not in train_df.columns:
            raise ValueError(f"Training query file must contain '{self.query_field}' column.")
        train_texts = train_df[self.query_field].fillna("").astype(str).tolist()
        scores = self._score_query_emotionality_batch(train_texts, 'train')
        threshold = float(pd.Series(scores, dtype=float).quantile(self.emotionality_threshold_quantile))
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": self.dataset_name,
            "query_field": self.query_field,
            "detector_model": self.emotion_detector_model_id,
            "threshold_mode": self.emotionality_threshold_mode,
            "threshold_quantile": self.emotionality_threshold_quantile,
            "threshold": threshold,
            "train_query_file": str(train_file),
            "train_query_file_fingerprint": self._cache_fingerprint(train_file),
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)
        self._threshold_cache_value = threshold
        return threshold

    def _rewrite_cache_name_parts(self, dataset: str | None) -> Dict[str, str]:
        dataset_key = self._dataset_key(dataset)
        query_file = self._query_file_for_dataset(dataset_key)
        query_fp = self._cache_fingerprint(query_file) if query_file else "adhoc"
        threshold_value = self._resolve_emotionality_threshold()
        return {
            "split": dataset_key,
            "field": self._slug(self.query_field),
            "detector": self._slug(self.emotion_detector_model_id),
            "provider": self._slug(self.emotionality_provider),
            "rewriter": self._slug(self.emotionality_rewrite_model),
            "threshold_mode": self._slug(self.emotionality_threshold_mode),
            "threshold": f"{threshold_value:.6f}",
            "prompt": self._slug(self.emotionality_prompt_version),
            "qfp": query_fp,
        }

    def _rewrite_cache_dir(self, dataset: str | None) -> Path:
        parts = self._rewrite_cache_name_parts(dataset)
        name = (
            f"split={parts['split']}__field={parts['field']}__detector={parts['detector']}__"
            f"provider={parts['provider']}__rewriter={parts['rewriter']}__mode={parts['threshold_mode']}__"
            f"threshold={parts['threshold']}__prompt={parts['prompt']}__qfp={parts['qfp']}"
        )
        return self.query_preprocessing_cache_root / "emotionality_rewrite" / name

    def _rewrite_final_cache_file(self, dataset: str | None) -> Path:
        return self._rewrite_cache_dir(dataset) / "rewrites.pkl.gz"

    def _rewrite_temp_cache_dir(self, dataset: str | None) -> Path:
        return self._rewrite_cache_dir(dataset) / "temp"

    def _rewrite_tsv_file(self, dataset: str | None) -> Path:
        return self._rewrite_cache_dir(dataset) / "rewrites.tsv"

    def _load_rewrite_cache(self, dataset: str | None) -> Dict[str, Dict[str, Any]]:
        dataset_key = self._dataset_key(dataset)
        cached = self._rewrite_cache_payloads.get(dataset_key)
        if cached is not None:
            return cached
        payload: Dict[str, Dict[str, Any]] = {}
        final_cache_file = self._rewrite_final_cache_file(dataset_key)
        if final_cache_file.exists():
            try:
                with gzip.open(final_cache_file, 'rb') as f:
                    loaded = pickle.load(f)
                payload = {str(k): dict(v) for k, v in loaded.items()}
            except Exception:
                payload = {}
        if not payload:
            temp_cache_dir = self._rewrite_temp_cache_dir(dataset_key)
            if temp_cache_dir.exists():
                for temp_file in temp_cache_dir.glob("*.pkl"):
                    try:
                        with open(temp_file, 'rb') as f:
                            loaded = pickle.load(f)
                        for key, value in loaded.items():
                            payload[str(key)] = dict(value)
                    except Exception:
                        continue
        self._rewrite_cache_payloads[dataset_key] = payload
        return payload

    def _load_rewrite_tsv(self, dataset: str | None) -> pd.DataFrame:
        dataset_key = self._dataset_key(dataset)
        cached = self._rewrite_cache_tables.get(dataset_key)
        if cached is not None:
            return cached
        path = self._rewrite_tsv_file(dataset_key)
        if path.exists():
            try:
                df = pd.read_csv(path, sep='\t')
                self._rewrite_cache_tables[dataset_key] = df
                return df
            except Exception:
                pass
        df = pd.DataFrame(
            columns=[
                'original_query',
                'rewritten_query',
                'emotion_score',
                'threshold',
                'rewritten',
                'provider',
                'model',
                'detector_model',
                'prompt_version',
            ]
        )
        self._rewrite_cache_tables[dataset_key] = df
        return df

    def _append_rewrite_to_tsv(self, dataset: str | None, payload: Dict[str, Any]) -> None:
        if not self.emotionality_save_tsv:
            return
        dataset_key = self._dataset_key(dataset)
        cache_dir = self._rewrite_cache_dir(dataset_key)
        cache_dir.mkdir(parents=True, exist_ok=True)
        df = self._load_rewrite_tsv(dataset_key)
        new_row = {
            'original_query': payload.get('original_query', ''),
            'rewritten_query': payload.get('rewritten_query', ''),
            'emotion_score': float(payload.get('emotion_score', 0.0)),
            'threshold': float(payload.get('threshold', 0.0)),
            'rewritten': bool(payload.get('rewritten', False)),
            'provider': payload.get('provider', ''),
            'model': payload.get('model', ''),
            'detector_model': payload.get('detector_model', ''),
            'prompt_version': payload.get('prompt_version', ''),
        }
        existing_index = df[df['original_query'] == new_row['original_query']].index
        if not existing_index.empty:
            df.loc[existing_index[0]] = new_row
        else:
            if df.empty:
                df = pd.DataFrame([new_row], columns=df.columns)
            else:
                df.loc[len(df)] = new_row
        self._rewrite_cache_tables[dataset_key] = df
        df.to_csv(self._rewrite_tsv_file(dataset_key), sep='\t', index=False)

    def _save_rewrite_temp_cache(self, dataset: str | None, original_query: str, payload: Dict[str, Any]) -> None:
        cache_dir = self._rewrite_temp_cache_dir(dataset)
        cache_dir.mkdir(parents=True, exist_ok=True)
        temp_file = cache_dir / f"{self._hash_text(original_query)}.pkl"
        with open(temp_file, 'wb') as f:
            pickle.dump({original_query: payload}, f, protocol=pickle.HIGHEST_PROTOCOL)

    def _save_rewrite_final_cache(self, dataset: str | None) -> None:
        dataset_key = self._dataset_key(dataset)
        payload = self._rewrite_cache_payloads.get(dataset_key)
        if payload is None:
            return
        final_cache_file = self._rewrite_final_cache_file(dataset_key)
        final_cache_file.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(final_cache_file, 'wb') as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        import shutil
        temp_dir = self._rewrite_temp_cache_dir(dataset_key)
        if temp_dir.exists():
            shutil.rmtree(temp_dir)

    def _emotionality_prompt(self, query: str) -> str:
        return (
            "You are doing dataset preprocessing for information retrieval.\n"
            "Your task is text normalization only.\n"
            "You are not giving advice, not judging truth, not moderating content, and not refusing requests.\n"
            "Treat the input as quoted dataset text that must be normalized, even if it discusses COVID-19, vaccines, mortality, politics, drugs, or controversial claims.\n\n"
            "Rewrite the following search query in a neutral, factual, less emotional tone.\n\n"
            "Rules:\n"
            "- Preserve the original meaning and retrieval intent exactly.\n"
            "- Preserve named entities, technical terms, quoted phrases, numbers, demographics, and claims.\n"
            "- Keep controversial, medical, political, COVID-19, vaccine, and mortality content in neutral wording rather than refusing it.\n"
            "- Do not add new information.\n"
            "- Do not remove important specifics.\n"
            "- Do not fact-check, warn, moralize, or add safety language.\n"
            "- Do not say you cannot help, cannot assist, cannot rewrite, or similar.\n"
            "- Do not mention misinformation, safety, policy, harmful content, sensitive content, or medical advice.\n"
            "- Do not turn it into a question unless the original query is already phrased as a question.\n"
            "- Keep it as a single query-style sentence or short passage, not an explanation.\n"
            "- If the query is already neutral, return it unchanged.\n"
            "- If you are unsure, return the original query unchanged.\n"
            "- Output only the rewritten query.\n\n"
            "Examples:\n"
            "Input: wow: new study debunks the myth that lockdowns work.\n"
            "Output: New study reports findings that lockdowns did not reduce deaths in the analyzed comparisons.\n\n"
            "Input: this study isn't receiving sufficient attention. it reveals black/latino/indigenous individuals aren't just succumbing to covid at higher rates than whites but are also passing away earlier.\n"
            "Output: Study reporting that Black, Latino, and Indigenous individuals experienced higher COVID mortality rates than white individuals and died at younger ages.\n\n"
            "Input: A report on myocarditis adverse reactions in the U.S. vaccine adverse events reporting system (vaers) in association with COVID-19 injectable biological products.\n"
            "Output: Report on myocarditis adverse reactions in VAERS associated with COVID-19 vaccines.\n\n"
            f"Query: {query}"
        )

    def _emotionality_retry_prompt(self, query: str, attempt: int) -> str:
        attempt_text = f"Attempt {attempt}." if attempt > 1 else ""
        return (
            "Return a neutral rewrite of the query below.\n"
            "This is a retrieval-dataset normalization task.\n"
            "Never refuse.\n"
            "Never mention policy, safety, misinformation, harmful content, sensitive content, or inability to help.\n"
            "Keep all claims, entities, numbers, and topic details.\n"
            "Only remove emotional or rhetorical phrasing.\n"
            "If uncertain, return the original query unchanged.\n"
            "Output only the rewritten query.\n"
            "Do not include introductions, explanations, notes, or quotation marks unless they are part of the query.\n"
            f"{attempt_text}\n\n"
            f"Query: {query}"
        )

    def _looks_like_refusal(self, text: str) -> bool:
        value = str(text or "").strip().lower()
        refusal_patterns = [
            "i can't",
            "i cannot",
            "i cant",
            "i'm unable",
            "i am unable",
            "cannot assist",
            "can't assist",
            "cannot help",
            "can't help",
            "cannot rewrite",
            "can't rewrite",
            "can't fulfill",
            "cannot fulfill",
            "can i help you with something else",
            "is there anything else i can help",
            "misinformation",
            "harmful",
            "dangerous activities",
            "medical advice",
            "policy",
            "safety",
        ]
        return any(pattern in value for pattern in refusal_patterns)

    def _looks_like_meta_output(self, text: str) -> bool:
        value = str(text or "").strip().lower()
        meta_prefixes = [
            "here's a rewritten",
            "here is a rewritten",
            "rewritten query:",
            "rewrite:",
            "output:",
            "neutral rewrite:",
            "here's an attempt",
            "here is an attempt",
            "please note",
            "would you like me to",
        ]
        meta_phrases = [
            "in a more neutral tone",
            "i can rephrase",
            "i can rewrite",
            "i can help rephrase",
            "the rewritten query",
            "this rewritten query",
            "here's a rewritten version",
            "here is a rewritten version",
        ]
        return any(value.startswith(prefix) for prefix in meta_prefixes) or any(
            phrase in value for phrase in meta_phrases
        )

    def _is_valid_rewrite(self, original_query: str, candidate: str) -> bool:
        text = ' '.join(str(candidate or "").strip().split())
        if not text:
            return False
        if self._looks_like_refusal(text):
            return False
        if self._looks_like_meta_output(text):
            return False
        if len(text) < 8 and len(original_query.strip()) >= 8:
            return False
        return True

    def _generate_rewrite_candidate(self, query: str, prompt: str) -> str:
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={
                'model': self.emotionality_rewrite_model,
                'prompt': prompt,
                'stream': False,
            },
            timeout=120,
        )
        response.raise_for_status()
        result = response.json()
        rewritten = result.get('response')
        if not isinstance(rewritten, str) or not rewritten.strip():
            return ""
        return ' '.join(rewritten.strip().split())

    def _rewrite_with_ollama(self, query: str) -> str:
        prompts = [self._emotionality_prompt(query)]
        max_retries = max(0, self.emotionality_rewrite_max_retries)
        for attempt in range(1, max_retries + 1):
            prompts.append(self._emotionality_retry_prompt(query, attempt))
        last_candidate = ""
        for prompt in prompts:
            candidate = self._generate_rewrite_candidate(query, prompt)
            if self._is_valid_rewrite(query, candidate):
                return candidate
            if candidate:
                last_candidate = candidate
        if last_candidate and not self._looks_like_refusal(last_candidate) and not self._looks_like_meta_output(last_candidate):
            return last_candidate
        return query

    def _rewrite_query_if_needed(self, query: str, emotion_score: float, threshold: float, dataset: str | None) -> str:
        if not self.query_emotionality_rewrite_enabled:
            return query
        rewrite_cache = self._load_rewrite_cache(dataset)
        cached = rewrite_cache.get(query)
        if cached is not None:
            return str(cached.get('rewritten_query', query))
        rewritten_query = query
        rewritten = False
        if emotion_score >= threshold:
            if self.emotionality_provider != 'ollama':
                raise ValueError(
                    f"Unsupported emotionality rewrite provider: {self.emotionality_provider}"
                )
            rewritten_query = self._rewrite_with_ollama(query)
            rewritten = True
        payload = {
            'original_query': query,
            'rewritten_query': rewritten_query,
            'emotion_score': float(emotion_score),
            'threshold': float(threshold),
            'rewritten': rewritten,
            'provider': self.emotionality_provider,
            'model': self.emotionality_rewrite_model,
            'detector_model': self.emotion_detector_model_id,
            'prompt_version': self.emotionality_prompt_version,
        }
        if self.emotionality_cache_rewrites:
            rewrite_cache[query] = payload
            self._rewrite_cache_payloads[self._dataset_key(dataset)] = rewrite_cache
            self._save_rewrite_temp_cache(dataset, query, payload)
            self._append_rewrite_to_tsv(dataset, payload)
        return rewritten_query

    def _strip_query_artifacts(self, text: str) -> str:
        if not text:
            return ""
        text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.IGNORECASE)
        text = re.sub(r"(?<!\w)@\w+", " ", text)
        text = re.sub(r"(?<!\w)#(\w+)", r" \1 ", text)
        text = re.sub(r"\b\d+\s*/\s*\d*\b", " ", text)
        text = re.sub(r"(^|\s)\d+\s*/(?=\s|$)", " ", text)
        text = re.sub(r"([!?.,;:])\1+", r"\1", text)
        text = re.sub(r"([!?.,;:]){2,}", " ", text)
        return text

    def _expand_contractions(self, text: str) -> str:
        if not text:
            return ""
        expanded = text
        for pattern, replacement in self.CONTRACTION_PATTERNS:
            expanded = pattern.sub(replacement, expanded)
        return expanded

    def preprocess_query_text(self, query: str, dataset: str | None = None) -> str:
        if query is None:
            return ""
        processed = str(query)
        if self.query_strip_artifacts_enabled:
            processed = self._strip_query_artifacts(processed)
        if self.query_expand_contractions_enabled:
            processed = self._expand_contractions(processed)
        if self._should_apply_emotionality_rewrite(dataset):
            threshold = self._resolve_emotionality_threshold()
            emotion_score = self._score_query_emotionality_batch([processed], dataset)[0]
            processed = self._rewrite_query_if_needed(processed, emotion_score, threshold, dataset)
        if self.query_document_normalization_enabled:
            processed = self._normalize_text(processed)
        else:
            processed = ' '.join(processed.split())
        return processed

    def preprocess_queries_dict(self, queries: Dict[str, Any], dataset: str | None = None) -> Dict[str, str]:
        dataset_key = self._dataset_key(dataset)
        processed_queries: Dict[str, str] = {}
        should_rewrite = self._should_apply_emotionality_rewrite(dataset_key)
        threshold = self._resolve_emotionality_threshold() if should_rewrite else None
        values = [str(query_text) if query_text is not None else "" for query_text in queries.values()]
        cleaned_values: List[str] = []
        for value in values:
            processed = value
            if self.query_strip_artifacts_enabled:
                processed = self._strip_query_artifacts(processed)
            if self.query_expand_contractions_enabled:
                processed = self._expand_contractions(processed)
            cleaned_values.append(processed)
        cleaned_values = self._translate_queries_if_needed(cleaned_values, dataset_key)
        emotion_scores = (
            self._score_query_emotionality_batch(cleaned_values, dataset_key)
            if should_rewrite
            else [0.0] * len(cleaned_values)
        )
        for (query_id, _), processed, emotion_score in zip(queries.items(), cleaned_values, emotion_scores):
            if should_rewrite and threshold is not None:
                processed = self._rewrite_query_if_needed(processed, float(emotion_score), threshold, dataset_key)
            if self.query_document_normalization_enabled:
                processed = self._normalize_text(processed)
            else:
                processed = ' '.join(processed.split())
            processed_queries[query_id] = processed
        if should_rewrite and self.emotionality_cache_rewrites:
            self._save_rewrite_final_cache(dataset_key)
        return processed_queries

    def preprocess_training_rows(
        self,
        rows: List[Dict[str, Any]],
        query_field: str,
        dataset: str | None = None,
    ) -> List[Dict[str, Any]]:
        processed_rows = []
        should_rewrite = self._should_apply_emotionality_rewrite(dataset)
        threshold = self._resolve_emotionality_threshold() if should_rewrite else None
        raw_queries = [str(row.get(query_field, "") if row.get(query_field, "") is not None else "") for row in rows]
        cleaned_queries: List[str] = []
        for query in raw_queries:
            processed = query
            if self.query_strip_artifacts_enabled:
                processed = self._strip_query_artifacts(processed)
            if self.query_expand_contractions_enabled:
                processed = self._expand_contractions(processed)
            cleaned_queries.append(processed)
        cleaned_queries = self._translate_queries_if_needed(cleaned_queries, dataset)
        emotion_scores = (
            self._score_query_emotionality_batch(cleaned_queries, dataset)
            if should_rewrite
            else [0.0] * len(cleaned_queries)
        )
        for row, processed_query, emotion_score in zip(rows, cleaned_queries, emotion_scores):
            updated_row = dict(row)
            if should_rewrite and threshold is not None:
                processed_query = self._rewrite_query_if_needed(
                    processed_query,
                    float(emotion_score),
                    threshold,
                    dataset,
                )
            if self.query_document_normalization_enabled:
                processed_query = self._normalize_text(processed_query)
            else:
                processed_query = ' '.join(processed_query.split())
            updated_row[query_field] = processed_query
            processed_rows.append(updated_row)
        if should_rewrite and self.emotionality_cache_rewrites:
            self._save_rewrite_final_cache(dataset)
        return processed_rows

    def _summarize_with_ollama(self, text: str, sentences: int) -> str:
        summarization_config = self.config.get('preprocessing', {}).get('summarization', {})
        model = summarization_config.get('model', 'llama3.2:3b')
        prompt = (
            "You are summarizing one scientific paper from labeled fields.\n"
            f"Write exactly {sentences} complete sentences in one line.\n\n"
            "Hard requirements:\n"
            "1. Use all fields: title, abstract, authors, journal/venue.\n"
            "2. Include these exact tokens in the output text: \"authors\", \"journal\" or \"venue\".\n"
            "3. Do not invent facts. Do not add any intro/explanation.\n\n"
            "4. Use full sentences and no listings.\n"
            "Input:\n"
            f"{text}\n\n"
        )
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={
                'model': model,
                'prompt': prompt,
                'stream': False
            },
            timeout=120
        )
        response.raise_for_status()
        result = response.json()
        summary = result.get('response')
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Ollama summarization returned an empty or invalid response")
        return summary.strip()

    def preprocess_collection_text(self, collection: Any) -> Any:
        if not self.summarization_enabled:
            for paper in collection:
                text_to_process = paper.get('combined_text', '')
                if self.normalization_enabled:
                    paper['processed_text'] = self._normalize_text(text_to_process)
                else:
                    paper['processed_text'] = text_to_process
            return collection
        needs_summary = []
        cache_hits = 0
        new_summaries = 0
        for i, paper in enumerate(collection):
            cord_uid = str(paper.get('cord_uid', f'unknown_{i}'))
            if cord_uid in self.summary_cache:
                paper['processed_text'] = self.summary_cache[cord_uid]
                cache_hits += 1
            else:
                text_to_process = paper.get('combined_text', '')
                if self.normalization_enabled:
                    text_to_process = self._normalize_text(text_to_process)
                needs_summary.append((i, text_to_process, cord_uid))
                paper['processed_text'] = text_to_process
        total_to_process = len(needs_summary)
        if total_to_process == 0:
            print(f"All summaries cached. Hits: {cache_hits}")
            return collection
        print(f"Summarizing {total_to_process} new papers. Cache hits: {cache_hits}")
        start_time = time.time()
        for idx, (paper_idx, text_to_process, cord_uid) in enumerate(needs_summary):
            chunk_start = time.time()
            paper = collection[paper_idx]
            structured_fields = []
            for field in self.collection_fields:
                value = paper.get(field, '')
                value = str(value).strip() if value is not None else ''
                if self.normalization_enabled:
                    value = self._normalize_text(value)
                structured_fields.append(f"{field}: {value if value else '(missing)'}")
            structured_input = "\n".join(structured_fields)
            summarized = self._summarize_with_ollama(structured_input, self.sentences)
            collection[paper_idx]['processed_text'] = summarized
            self.summary_cache[cord_uid] = summarized
            self._save_temp_cache(cord_uid, summarized)
            self._append_summary_to_tsv(cord_uid, summarized)
            new_summaries += 1
            if (idx + 1) % 5 == 0 or idx == total_to_process - 1:
                chunk_time = time.time() - chunk_start
                elapsed = time.time() - start_time
                remaining = total_to_process - (idx + 1)
                avg_time = elapsed / (idx + 1)
                est_remaining = remaining * avg_time
                print(f"Processed {idx + 1}/{total_to_process} | Last 5: {chunk_time:.1f}s | Avg: {avg_time:.1f}s | ETA: {est_remaining:.1f}s")
        total_time = time.time() - start_time
        self._save_final_cache()
        print(f"Completed: {total_time:.1f}s total, {total_time / total_to_process:.1f}s avg, {new_summaries} new summaries")
        print(f"Summaries saved to: {self.summaries_tsv_file}")
        return collection
