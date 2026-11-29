from collections import Counter

import numpy as np

from bertopic_ja import BERTopic
from tests.fake_embedder import HashEmbedder


def _documents() -> list[str]:
    cats = [f"猫の病院とペットフードの話 {i}" for i in range(8)]
    meals = [f"料理のレシピと野菜の話 {i}" for i in range(8)]
    return cats + meals


def _fitted() -> BERTopic:
    model = BERTopic(
        embedding_model=HashEmbedder(),
        min_topic_size=4,
        n_neighbors=5,
        reduce_outliers=False,
    )
    model.fit_transform(_documents())
    return model


def test_exclude_keeps_the_japanese_analyzer():
    model = _fitted()
    documents = _documents()
    model.exclude("野菜")
    tokens = model.vectorizer_model.build_analyzer()("この野菜は病院である")
    assert "野菜" not in tokens
    assert "病院" in tokens
    assert "は" not in tokens
    assert model.embedding_model.calls[0] == documents
    assert documents not in model.embedding_model.calls[1:]


def test_refit_reuses_embeddings():
    model = _fitted()
    documents = _documents()
    model.refit(min_topic_size=4)
    assert model.embedding_model.calls[0] == documents
    assert documents not in model.embedding_model.calls[1:]
    assert model.topics_ is not None
    assert len(model.topics_) == 16


def test_from_yaml_override_reaches_the_model(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("min_topic_size: 6\nexclude:\n  - 野菜\n", encoding="utf-8")
    model = BERTopic.from_yaml(path, min_topic_size=4, embedding_model=HashEmbedder(), n_neighbors=5, reduce_outliers=False)
    assert model.ja_config.min_topic_size == 4
    assert model.ja_config.exclude == ["野菜"]
    model.fit_transform(_documents())
    tokens = model.vectorizer_model.build_analyzer()("野菜の料理")
    assert "野菜" not in tokens


def test_explain_uses_current_exclude_list():
    model = BERTopic(embedding_model=HashEmbedder(), exclude=["料理"])
    explained = model.explain("あの料理は高い")
    assert "料理" not in explained["kept"]
    reasons = {item["token"]: item["reason"] for item in explained["dropped"]}
    assert reasons["料理"] == "除外"


def test_topic_words_are_content_nouns():
    model = _fitted()
    words = [
        word
        for topic_id in model.get_topics()
        if topic_id != -1
        for word, _score in model.get_topic(topic_id)
    ]
    assert words
    assert all(words)
    assert "猫" in words
    assert "話" in words
    assert "野菜" in words


def test_from_yaml_pos_reaches_the_analyzer(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("pos:\n  - 名詞\nmin_topic_size: 4\n", encoding="utf-8")
    model = BERTopic.from_yaml(
        path,
        embedding_model=HashEmbedder(),
        n_neighbors=5,
        reduce_outliers=False,
    )
    assert model.ja_config.pos == ["名詞"]
    tokens = model.vectorizer_model.build_analyzer()("高い病院で使いにくかった")
    assert tokens == ["病院"]


def test_default_analyzer_keeps_lemmas():
    model = BERTopic(embedding_model=HashEmbedder(), min_topic_size=4, n_neighbors=5)
    tokens = model.vectorizer_model.build_analyzer()("使いにくかった製品は高かった。道具を使った。")
    assert tokens == ["使いにくい", "製品", "高い", "道具", "使う"]
    assert model.ja_config.stopwords == []


def test_exclude_drops_a_verb_without_a_preset_list():
    model = BERTopic(embedding_model=HashEmbedder(), min_topic_size=4, n_neighbors=5, stopwords=["こと"])
    analyzer = model.vectorizer_model.build_analyzer()
    assert "見る" in analyzer("良い方法を見る")
    assert "こと" not in analyzer("作ったことがある")
    model.exclude("見る")
    assert "見る" not in model.vectorizer_model.build_analyzer()("良い方法を見る")
    assert "方法" in model.vectorizer_model.build_analyzer()("良い方法を見る")


def test_long_joined_documents_fit_and_exclude():
    from bertopic_ja._tokenizer import _MAX_INPUT_BYTES

    def grow(unit: str) -> str:
        text = unit
        while len(" ".join([text] * 8).encode("utf-8")) <= _MAX_INPUT_BYTES:
            text += unit
        return text

    cats = [grow("猫の病院とペットフードの話です。")] * 8
    meals = [grow("料理のレシピと野菜の話です。")] * 8
    assert len(" ".join(cats).encode("utf-8")) > _MAX_INPUT_BYTES
    model = BERTopic(
        embedding_model=HashEmbedder(),
        min_topic_size=4,
        n_neighbors=5,
        reduce_outliers=False,
    )
    topics, _probs = model.fit_transform(cats + meals)
    assert len(topics) == 16
    info = model.exclude("野菜")
    assert info is not None
    words = {word for values in info["Representation"] for word in values}
    assert "野菜" not in words
    assert "病院" in words or "猫" in words


def test_embeddings_follow_the_documents():
    embedder = HashEmbedder()
    vectors = embedder.embed(["猫", "料理"])
    assert np.argmax(vectors[0]) == 0
    assert np.argmax(vectors[1]) == 1


def test_fit_resolves_default_embedding_model(monkeypatch):
    backend = HashEmbedder()
    monkeypatch.setattr(
        "bertopic_ja._model.select_backend",
        lambda model, language=None: backend,
    )
    model = BERTopic(min_topic_size=4, n_neighbors=5, reduce_outliers=False)
    topics, _probs = model.fit_transform(_documents())
    assert model.embedding_model is backend
    assert len(topics) == 16


def _configured() -> BERTopic:
    model = BERTopic(
        embedding_model=HashEmbedder(),
        min_topic_size=4,
        n_neighbors=5,
        reduce_outliers=False,
        exclude=["ペット"],
        protect=["あ"],
        fillers=["えーと"],
        pos=["名詞", "動詞"],
        stopwords=["こと"],
    )
    model.fit_transform(_documents())
    return model


def _ja_settings(model: BERTopic) -> dict[str, list[str]]:
    config = model.ja_config
    return {
        "exclude": list(config.exclude),
        "protect": list(config.protect),
        "fillers": list(config.fillers),
        "pos": list(config.pos),
        "stopwords": list(config.stopwords),
    }


def _info_rows(model: BERTopic) -> list[tuple]:
    rows = []
    for record in model.get_topic_info().to_dict(orient="records"):
        docs = record.get("Representative_Docs")
        rows.append(
            (
                int(record["Topic"]),
                int(record["Count"]),
                record["Name"],
                tuple(record["Representation"]),
                tuple(docs) if isinstance(docs, list) else docs,
            )
        )
    return rows


def test_reduce_outliers_true_and_false():
    docs = _documents()
    for enabled in (True, False):
        model = BERTopic(
            embedding_model=HashEmbedder(),
            min_topic_size=4,
            n_neighbors=5,
            reduce_outliers=enabled,
        )
        topics, _probs = model.fit_transform(docs)
        assert len(topics) == len(docs)
        assert len(model.get_topic_info()) >= 1


def test_reduce_outliers_handles_noise_documents():
    model = _fitted()
    topics = list(model.topics_)
    topics[0] = -1
    model.topic_sizes_ = dict(Counter(topics))
    updated = model.reduce_outliers(model._documents, topics)
    assert len(updated) == len(topics)
    assert all(isinstance(topic, (int, np.integer)) for topic in updated)


def test_exclude_keeps_topic_info_explain_suggest_and_refit():
    model = _fitted()
    info = model.exclude("野菜", "料理", "レシピ", "話")
    assert info is not None
    representations = {int(topic): words for topic, words in zip(info["Topic"], info["Representation"])}
    assert representations
    assert any(words == [] for words in representations.values())
    assert any(words for words in representations.values())
    explained = model.explain("野菜の料理は病院である")
    assert "野菜" not in explained["kept"]
    assert "病院" in explained["kept"]
    suggested = model.suggest()
    assert list(suggested.columns) == ["token", "n_topics", "topic_fraction", "doc_frequency"]
    topics, _probs = model.refit(min_topic_size=4)
    assert len(topics) == 16
    assert len(model.get_topic_info()) >= 1
    model.explain("猫の病院")
    model.suggest()


def test_get_params_ignores_ja_only_constructor_arguments():
    model = BERTopic(embedding_model=HashEmbedder(), fillers=["えーと"], exclude=["こと"])
    params = model.get_params()
    assert "fillers" not in params
    assert "exclude" not in params
    assert "vectorizer_model" in params
    assert model.ja_config.fillers == ["えーと"]


def test_save_load_round_trip(tmp_path):
    model = _configured()
    before = _info_rows(model)
    settings = _ja_settings(model)
    words = {word for row in before for word in row[3]}
    assert "野菜" in words

    pickle_path = tmp_path / "model.pkl"
    safe_path = tmp_path / "model_dir"
    model.save(pickle_path)
    model.save(safe_path, serialization="safetensors", save_embedding_model=False)

    loaded_pickle = BERTopic.load(pickle_path)
    loaded_safe = BERTopic.load(safe_path, embedding_model=HashEmbedder())
    for loaded in (loaded_pickle, loaded_safe):
        assert type(loaded).__module__ == "bertopic_ja._model"
        assert _info_rows(loaded) == before
        assert _ja_settings(loaded) == settings
        assert loaded._embeddings is not None
        assert loaded._embeddings.shape == model._embeddings.shape
        documents = list(loaded._documents)
        calls = len(loaded.embedding_model.calls)
        loaded.refit(min_topic_size=4)
        assert documents not in loaded.embedding_model.calls[calls:]

    model.exclude("野菜")
    excluded = _info_rows(model)
    assert "野菜" not in {word for row in excluded for word in row[3]}
    for path, embedding in (
        (pickle_path, None),
        (safe_path, HashEmbedder()),
    ):
        loaded = BERTopic.load(path, embedding_model=embedding)
        loaded.exclude("野菜")
        assert _info_rows(loaded) == excluded
        assert loaded.ja_config.exclude == model.ja_config.exclude
        tokens = loaded.vectorizer_model.build_analyzer()("この野菜は病院である")
        assert "野菜" not in tokens
        assert "病院" in tokens


def test_fit_resolves_string_embedding_model(monkeypatch):
    backend = HashEmbedder()
    monkeypatch.setattr(
        "bertopic_ja._model.select_backend",
        lambda model, language=None: backend,
    )
    model = BERTopic(
        embedding_model="some/model-name",
        min_topic_size=4,
        n_neighbors=5,
        reduce_outliers=False,
    )
    topics, _probs = model.fit_transform(_documents())
    assert model.embedding_model is backend
    assert len(topics) == 16
