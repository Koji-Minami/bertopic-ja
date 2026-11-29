"""BERTopic を日本語の初期値で包む。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from bertopic import BERTopic as _BERTopic
from bertopic.backend import BaseEmbedder
from bertopic.backend._utils import select_backend
from bertopic.representation import KeyBERTInspired
from hdbscan import HDBSCAN
from umap import UMAP

from bertopic_ja._config import Config
from bertopic_ja._tokenizer import DEFAULT_POS, build_vectorizer, explain_text, strip_fillers

_JA_STATE_NAME = "bertopic_ja.json"
_JA_EMBEDDINGS_NAME = "document_embeddings.npy"


class BERTopic(_BERTopic):
    """日本語文書から、どんなトピックが話されているかを探索する。

    呼び出し方は公式の BERTopic と同じです。埋め込みの初期値は
    ``language="multilingual"`` です。トピック語は Sudachi（モード C）の
    名詞・形容詞・動詞・形状詞で、フィラーはトピック語からだけ外します。

    これは Maarten Grootendorst の BERTopic の公式サブプロジェクトでは
    ありません。https://github.com/MaartenGr/BERTopic
    """

    def __init__(
        self,
        *,
        min_topic_size: int = 10,
        nr_topics: int | str | None = None,
        n_neighbors: int | None = None,
        reduce_outliers: bool = True,
        embedding_model: Any = None,
        exclude: list[str] | None = None,
        protect: list[str] | None = None,
        fillers: list[str] | None = None,
        pos: list[str] | None = None,
        stopwords: list[str] | None = None,
    ) -> None:
        self.ja_config = Config(
            min_topic_size=min_topic_size,
            nr_topics=nr_topics,
            n_neighbors=n_neighbors,
            reduce_outliers=reduce_outliers,
            embedding_model=embedding_model,
            exclude=list(exclude or []),
            protect=list(protect or []),
            fillers=list(fillers or []),
            pos=list(DEFAULT_POS if pos is None else pos),
            stopwords=list(stopwords or []),
        )
        self._documents: list[str] = []
        self._embeddings = None
        self._fitted = False
        umap_model = self._make_umap(n_docs=max(min_topic_size + 2, 32))
        init_kwargs: dict[str, Any] = {
            "language": "multilingual",
            "umap_model": umap_model,
            "hdbscan_model": self._make_hdbscan(self.ja_config.min_topic_size),
            "vectorizer_model": build_vectorizer(self.ja_config),
            "representation_model": KeyBERTInspired(),
            "min_topic_size": self.ja_config.min_topic_size,
            "nr_topics": self.ja_config.nr_topics,
            "calculate_probabilities": False,
            "verbose": False,
        }
        if embedding_model is not None:
            init_kwargs["embedding_model"] = embedding_model
        super().__init__(**init_kwargs)

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides: Any) -> BERTopic:
        """YAML を読み、同じ項目の引数があれば引数を優先する。"""
        config = Config.from_yaml(path, overrides)
        return cls(
            min_topic_size=config.min_topic_size,
            nr_topics=config.nr_topics,
            n_neighbors=config.n_neighbors,
            reduce_outliers=config.reduce_outliers,
            embedding_model=config.embedding_model,
            exclude=config.exclude,
            protect=config.protect,
            fillers=config.fillers,
            pos=config.pos,
            stopwords=config.stopwords,
        )

    def to_yaml(self, path: str | Path) -> None:
        """今の設定を YAML に書き戻す。"""
        self.ja_config.to_yaml(path)

    @classmethod
    def _get_param_names(cls):
        """safetensors 保存が読む引数名を、親クラスのものに限る。

        公式の ``get_params`` は、このクラスの ``__init__`` に並ぶ名前を
        インスタンス属性として読む。``fillers`` などは ``ja_config`` にしか
        無いので、親の引数名を返さないと保存時に ``AttributeError`` になる。
        """
        return _BERTopic._get_param_names()

    def save(
        self,
        path,
        serialization: Literal["safetensors", "pickle", "pytorch"] = "pickle",
        save_embedding_model: bool | str = True,
        save_ctfidf: bool = False,
    ):
        """学習済みモデルを保存する。日本語の設定も一緒に書く。"""
        super().save(
            path,
            serialization=serialization,
            save_embedding_model=save_embedding_model,
            save_ctfidf=save_ctfidf,
        )
        if serialization in {"safetensors", "pytorch"}:
            self._write_ja_state(Path(path))

    @classmethod
    def load(cls, path: str, embedding_model=None):
        """保存したモデルを読む。日本語の設定も戻す。"""
        loaded = super().load(path, embedding_model=embedding_model)
        directory = Path(path)
        state_path = directory / _JA_STATE_NAME
        if not state_path.is_file():
            return loaded
        state = json.loads(state_path.read_text(encoding="utf-8"))
        loaded.__class__ = cls
        loaded.ja_config = Config.from_mapping(state["ja_config"])
        loaded._documents = [str(document) for document in state.get("documents") or []]
        loaded._fitted = bool(state.get("fitted"))
        embeddings_path = directory / _JA_EMBEDDINGS_NAME
        if embeddings_path.is_file():
            loaded._embeddings = np.load(embeddings_path)
        else:
            loaded._embeddings = None
        representative_docs = state.get("representative_docs") or {}
        loaded.representative_docs_ = {
            int(topic_id): [str(document) for document in documents]
            for topic_id, documents in representative_docs.items()
        }
        loaded.vectorizer_model = build_vectorizer(loaded.ja_config)
        if loaded.representation_model is None:
            loaded.representation_model = KeyBERTInspired()
        return loaded

    def _write_ja_state(self, directory: Path) -> None:
        payload = {
            "ja_config": self.ja_config.to_dict(),
            "documents": list(self._documents),
            "fitted": bool(self._fitted),
            "representative_docs": {
                str(int(topic_id)): [str(document) for document in documents]
                for topic_id, documents in (self.representative_docs_ or {}).items()
            },
        }
        directory.mkdir(exist_ok=True, parents=True)
        (directory / _JA_STATE_NAME).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if self._embeddings is not None:
            np.save(directory / _JA_EMBEDDINGS_NAME, np.asarray(self._embeddings))

    def fit_transform(self, documents, embeddings=None, **kwargs):
        """文書をクラスタリングし、トピック番号の列を返す。"""
        docs = self._prepare_documents(documents)
        self._documents = docs
        self.umap_model = self._make_umap(len(docs))
        self.hdbscan_model = self._make_hdbscan(self.ja_config.min_topic_size)
        if embeddings is None:
            if not isinstance(self.embedding_model, BaseEmbedder):
                self.embedding_model = select_backend(self.embedding_model, language=self.language)
            embeddings = self.embedding_model.embed(docs)
        self._embeddings = embeddings
        topics, probs = super().fit_transform(docs, embeddings=embeddings, **kwargs)
        if self.ja_config.reduce_outliers:
            topics = self._apply_outlier_reduction(docs, topics)
        self._drop_blank_topic_words()
        self._fitted = True
        return topics, probs

    def exclude(self, *words: str | list[str]) -> pd.DataFrame | None:
        """トピック語から外す。埋め込みとクラスタは変えない。"""
        for word in _flatten(words):
            if word not in self.ja_config.exclude:
                self.ja_config.exclude.append(word)
        self._replace_vectorizer(update=self._fitted)
        if not self._fitted:
            return None
        return self.get_topic_info()

    def get_topic_info(self, topic: int | None = None) -> pd.DataFrame:
        """トピックの一覧を返す。語が無くなったトピックも空のリストで返す。"""
        original = getattr(self, "topic_representations_", None)
        replaced = False
        if original:
            safe: dict[int, list] = {}
            for topic_id, pairs in original.items():
                usable = [(word, score) for word, score in (pairs or []) if word]
                if usable:
                    safe[topic_id] = usable
                else:
                    safe[topic_id] = [("", 0.0)]
                    replaced = True
            if replaced:
                self.topic_representations_ = safe
        try:
            info = super().get_topic_info(topic)
        finally:
            if replaced:
                self.topic_representations_ = original
        if "Representation" in info.columns:
            info = info.copy()
            info["Representation"] = info["Representation"].map(_without_blank_words)
        return info

    def refit(self, min_topic_size: int | None = None, nr_topics: int | str | None = None):
        """クラスタの粗さだけを変えて学習し直す。埋め込みは再利用する。"""
        self._check_fitted()
        if min_topic_size is not None:
            self.ja_config.min_topic_size = int(min_topic_size)
            self.min_topic_size = self.ja_config.min_topic_size
            self.hdbscan_model = self._make_hdbscan(self.ja_config.min_topic_size)
        if nr_topics is not None:
            self.ja_config.nr_topics = nr_topics
            self.nr_topics = nr_topics
        self.umap_model = self._make_umap(len(self._documents))
        topics, probs = super().fit_transform(self._documents, embeddings=self._embeddings)
        if self.ja_config.reduce_outliers:
            topics = self._apply_outlier_reduction(self._documents, topics)
        self._drop_blank_topic_words()
        return topics, probs

    def suggest(self) -> pd.DataFrame:
        """多くのトピックに出る語を、文書頻度とともに返す。"""
        self._check_fitted()
        topic_words = self.get_topics()
        topic_ids = [topic_id for topic_id in topic_words if topic_id != -1]
        in_topics: dict[str, int] = {}
        for topic_id in topic_ids:
            seen: set[str] = set()
            for word, _score in topic_words[topic_id]:
                if word and word not in seen:
                    seen.add(word)
                    in_topics[word] = in_topics.get(word, 0) + 1
        analyzer = self.vectorizer_model.build_analyzer()
        doc_counts: dict[str, int] = {}
        for document in self._documents:
            for token in set(analyzer(document)):
                doc_counts[token] = doc_counts.get(token, 0) + 1
        n_topics = max(len(topic_ids), 1)
        n_docs = max(len(self._documents), 1)
        rows = []
        for token in set(in_topics) | set(doc_counts):
            topic_count = in_topics.get(token, 0)
            rows.append(
                {
                    "token": token,
                    "n_topics": topic_count,
                    "topic_fraction": round(topic_count / n_topics, 3),
                    "doc_frequency": round(doc_counts.get(token, 0) / n_docs, 3),
                }
            )
        frame = pd.DataFrame(rows, columns=["token", "n_topics", "topic_fraction", "doc_frequency"])
        if frame.empty:
            return frame
        return frame.sort_values(["topic_fraction", "doc_frequency"], ascending=False).reset_index(drop=True)

    def explain(self, text: str) -> dict[str, list]:
        """1文について、残す語と落とした理由を返す。"""
        return explain_text(text, self.ja_config)

    def preview_exclude(self, words: list[str]) -> list[dict[str, Any]]:
        """除外したあとのトピック語を、設定を変えずに見る。"""
        self._check_fitted()
        before = _topic_words(self)
        old_exclude = list(self.ja_config.exclude)
        old_vectorizer = self.vectorizer_model
        old_representation = self.representation_model
        try:
            self.ja_config.exclude = old_exclude + [word for word in words if word not in old_exclude]
            self.vectorizer_model = build_vectorizer(self.ja_config)
            self.update_topics(
                self._documents,
                vectorizer_model=self.vectorizer_model,
                representation_model=old_representation,
            )
            self._drop_blank_topic_words()
            after = _topic_words(self)
        finally:
            self.ja_config.exclude = old_exclude
            self.vectorizer_model = old_vectorizer
            self.update_topics(
                self._documents,
                vectorizer_model=old_vectorizer,
                representation_model=old_representation,
            )
            self._drop_blank_topic_words()
        topic_ids = sorted(set(before) | set(after))
        return [
            {"topic": topic_id, "before": before.get(topic_id, []), "after": after.get(topic_id, [])}
            for topic_id in topic_ids
        ]

    def _prepare_documents(self, documents) -> list[str]:
        docs = ["" if document is None else str(document) for document in documents]
        if len(docs) < 3:
            raise ValueError("文書は3件以上必要です。")
        if self.ja_config.min_topic_size >= len(docs):
            raise ValueError("min_topic_size は文書数より小さくしてください。")
        if not self.ja_config.fillers:
            return docs
        return [strip_fillers(document, self.ja_config.fillers) for document in docs]

    def _replace_vectorizer(self, update: bool) -> None:
        self.vectorizer_model = build_vectorizer(self.ja_config)
        if not update:
            return
        self.update_topics(
            self._documents,
            vectorizer_model=self.vectorizer_model,
            representation_model=self.representation_model,
        )
        self._drop_blank_topic_words()

    def _apply_outlier_reduction(self, documents: list[str], topics) -> list[int]:
        if topics is None or -1 not in set(topics):
            return topics
        updated = self.reduce_outliers(documents, topics)
        self.update_topics(
            documents,
            topics=updated,
            vectorizer_model=self.vectorizer_model,
            representation_model=self.representation_model,
        )
        self._drop_blank_topic_words()
        return list(self.topics_)

    def _make_umap(self, n_docs: int) -> UMAP:
        neighbors = self.ja_config.n_neighbors
        if neighbors is None:
            neighbors = 5 if n_docs < 500 else 15
        neighbors = max(2, min(int(neighbors), max(n_docs - 1, 2)))
        n_components = min(5, neighbors - 1)
        options: dict[str, Any] = {
            "n_neighbors": neighbors,
            "n_components": n_components,
            "min_dist": 0.0,
            "metric": "cosine",
            "random_state": 42,
            "init": "random",
            "n_jobs": 1,
            "compatibility_layout": True,
        }
        try:
            return UMAP(**options)
        except TypeError:
            options.pop("compatibility_layout")
            return UMAP(**options)

    def _make_hdbscan(self, min_topic_size: int) -> HDBSCAN:
        return HDBSCAN(
            min_cluster_size=min_topic_size,
            min_samples=max(1, min_topic_size // 2),
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
        )

    def _drop_blank_topic_words(self) -> None:
        """空文字だけのトピック語を、そのトピックに残った語の出現順に戻す。

        KeyBERTInspired は候補語が少ないと空文字を足す。類似度で空文字が
        上位になると、トピック名が空白になる。
        """
        representations = getattr(self, "topic_representations_", None)
        if not representations:
            return
        repaired: dict[int, list[tuple[str, float]]] = {}
        for topic_id, pairs in representations.items():
            words = [(str(word), float(score)) for word, score in pairs if word]
            repaired[topic_id] = words or self._words_from_documents(topic_id)
        self.topic_representations_ = repaired

    def _words_from_documents(self, topic_id: int) -> list[tuple[str, float]]:
        analyzer = self.vectorizer_model.build_analyzer()
        counts: dict[str, int] = {}
        for document, topic in zip(self._documents, self.topics_):
            if topic != topic_id:
                continue
            for token in analyzer(document):
                if token:
                    counts[token] = counts.get(token, 0) + 1
        ranked = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        return [(word, float(count)) for word, count in ranked[:10]]

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("fit_transform を先に呼んでください。")


def _without_blank_words(words):
    if not isinstance(words, (list, tuple)):
        return words
    return [word for word in words if word]


def _flatten(words: tuple[str | list[str], ...]) -> list[str]:
    flat: list[str] = []
    for word in words:
        if isinstance(word, (list, tuple, set)):
            flat.extend(str(item) for item in word)
        else:
            flat.append(str(word))
    return flat


def _topic_words(model: BERTopic) -> dict[int, list[str]]:
    return {
        topic_id: [word for word, _score in words]
        for topic_id, words in model.get_topics().items()
    }
