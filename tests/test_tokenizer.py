import pickle

from bertopic_ja._config import Config
from bertopic_ja._tokenizer import (
    _MAX_INPUT_BYTES,
    _WINDOW_CHARS,
    _drop_reason,
    build_vectorizer,
    explain_text,
    iter_morphemes,
    strip_fillers,
    tokenizer,
)


def test_topic_words_keep_nouns_and_drop_fillers():
    explained = explain_text("えー、あの本は病院です", Config())
    assert "病院" in explained["kept"]
    assert "本" in explained["kept"]
    dropped = {item["token"]: item["reason"] for item in explained["dropped"]}
    assert "えー" in dropped
    assert dropped["えー"] in {"フィラー", "感動詞"}
    assert "は" in dropped
    assert "本" not in dropped
    assert "病院" not in dropped


def test_fillers_do_not_eat_demonstratives():
    cleaned = strip_fillers("えー、あの本は高い", ["えー", "あの"])
    assert "えー" not in cleaned
    assert "本" in cleaned
    assert "あの" in cleaned


def test_default_pos_emits_verb_and_adjective_lemmas():
    explained = explain_text("使いにくかった製品は高かった。新しい道具を使った。", Config())
    assert explained["kept"] == ["使いにくい", "製品", "高い", "新しい", "道具", "使う"]


def test_nouns_only_pos_drops_verbs_and_adjectives():
    explained = explain_text("高い病院で使った", Config(pos=["名詞"]))
    assert explained["kept"] == ["病院"]
    dropped = {item["token"]: item["reason"] for item in explained["dropped"]}
    assert dropped["高い"] == "形容詞"
    assert dropped["使っ"] == "動詞"


def test_default_keeps_verbs_and_formal_nouns():
    explained = explain_text("良い方法を見て行く。レシピを見ることができる。", Config())
    assert explained["kept"] == ["良い", "方法", "見る", "行く", "レシピ", "見る", "こと", "出来る"]
    assert Config().stopwords == []


def test_exclude_and_stopwords_drop_only_listed_words():
    excluded = explain_text("良い方法を見て行く", Config(exclude=["見る"]))
    assert excluded["kept"] == ["良い", "方法", "行く"]
    reasons = {item["token"]: item["reason"] for item in excluded["dropped"]}
    assert reasons["見"] == "除外"

    stopped = explain_text("作ったことがある", Config(stopwords=["こと"]))
    assert stopped["kept"] == ["作る", "有る"]
    stopped_reasons = {item["token"]: item["reason"] for item in stopped["dropped"]}
    assert stopped_reasons["こと"] == "ストップワード"


def test_protect_keeps_fillers_and_overrides_stopwords():
    explained = explain_text("えー、病院です", Config(protect=["えー"]))
    assert "えー" in explained["kept"]
    assert "病院" in explained["kept"]

    kept = explain_text("製品を作ったことがある", Config(protect=["こと"], exclude=["製品"], stopwords=["こと"]))
    assert "こと" in kept["kept"]
    assert "作る" in kept["kept"]
    reasons = {item["token"]: item["reason"] for item in kept["dropped"]}
    assert reasons["製品"] == "除外"
    assert "こと" not in reasons


def test_optional_function_words_use_normalized_forms():
    words = ["為る", "有る", "成る", "居る", "こと", "物", "為"]
    explained = explain_text("したことがあり、部屋にいた。見たもののためになった。", Config(exclude=words))
    assert explained["kept"] == ["部屋", "見る"]


def test_default_pos_keeps_na_adjectives():
    explained = explain_text("丁寧で簡単な静かな説明", Config())
    assert explained["kept"] == ["丁寧", "簡単", "静か", "説明"]


def test_single_kanji_stays_and_kana_or_symbols_drop():
    explained = explain_text("駅から近い店で、雨の日も車で行けます。", Config())
    for word in ("駅", "店", "雨", "車"):
        assert word in explained["kept"]
    dropped = {item["token"] for item in explained["dropped"]}
    assert "から" in dropped
    assert "の" in dropped
    assert "も" in dropped
    assert "、" in dropped
    assert "。" in dropped
    normalized = explain_text("ひとのところに、そのとき。こと。", Config())
    assert "人" in normalized["kept"]
    assert "所" in normalized["kept"]
    assert "時" in normalized["kept"]
    assert "こと" in normalized["kept"]
    noun = ("名詞", "普通名詞")
    allowed = frozenset({"名詞"})
    empty = frozenset()
    assert _drop_reason("あ", "あ", "あ", noun, empty, empty, allowed, empty) == "1文字"
    assert _drop_reason("！", "！", "！", noun, empty, empty, allowed, empty) == "1文字"
    assert _drop_reason("駅", "駅", "駅", noun, empty, empty, allowed, empty) is None


def test_exclude_and_protect_match_dictionary_form():
    excluded = explain_text("予約をしました。", Config(exclude=["する"]))
    assert "為る" not in excluded["kept"]
    assert "予約" in excluded["kept"]
    plain = explain_text("予約をする。", Config(exclude=["する"]))
    assert plain["kept"] == ["予約"]
    stopped = explain_text("予約をしました。", Config(stopwords=["する"]))
    assert "為る" not in stopped["kept"]
    protected = explain_text("予約をしました。", Config(exclude=["為る"], protect=["する"]))
    assert "為る" in protected["kept"]
    assert "予約" in protected["kept"]


def test_vectorizer_tokenizer_splits_without_token_pattern():
    tokens = build_vectorizer(Config()).build_tokenizer()("駅から近い店で、雨の日も車で行けます。")
    assert "駅" in tokens
    assert "店" in tokens
    assert "雨" in tokens
    assert "車" in tokens


def _repeat_past(unit: str, limit: int) -> str:
    text = unit
    while len(text.encode("utf-8")) <= limit:
        text += unit
    return text


def _whole(text: str) -> list[tuple[str, str]]:
    tagger, mode = tokenizer()
    return [
        (morpheme.surface(), morpheme.normalized_form())
        for morpheme in tagger.tokenize(text, mode)
    ]


def _windowed(text: str) -> list[tuple[str, str]]:
    return [
        (morpheme.surface(), morpheme.normalized_form())
        for morpheme in iter_morphemes(text)
    ]


def test_windows_match_unsplit_tokens():
    sentence = "使いにくかった製品は高かった。新しい道具を使った。\n"
    text = sentence
    while len(text) <= _WINDOW_CHARS:
        text += sentence
    assert len(text.encode("utf-8")) < _MAX_INPUT_BYTES
    assert _windowed(text) == _whole(text)
    assert _windowed(sentence) == _whole(sentence)
    spaced = "猫の病院 料理のレシピ 雨の日 "
    spaced_text = spaced
    while len(spaced_text) <= _WINDOW_CHARS:
        spaced_text += spaced
    assert _windowed(spaced_text) == _whole(spaced_text)


def test_over_byte_limit_does_not_raise():
    with_breaks = _repeat_past("猫の病院です。\n", _MAX_INPUT_BYTES)
    without_breaks = _repeat_past("猫病院雨車", _MAX_INPUT_BYTES)
    assert len(with_breaks.encode("utf-8")) > _MAX_INPUT_BYTES
    assert len(without_breaks.encode("utf-8")) > _MAX_INPUT_BYTES
    analyzer = build_vectorizer(Config()).build_analyzer()
    with_tokens = analyzer(with_breaks)
    without_tokens = analyzer(without_breaks)
    assert "病院" in with_tokens
    assert "猫" in with_tokens
    assert "猫" in without_tokens
    assert "病院" in without_tokens
    surfaces = {morpheme.surface() for morpheme in iter_morphemes(without_breaks)}
    assert {"猫", "病院", "雨", "車"} <= surfaces
    explain_text(with_breaks, Config())
    explain_text(without_breaks, Config())


def test_analyzer_is_picklable():
    vectorizer = build_vectorizer(Config())
    restored = pickle.loads(pickle.dumps(vectorizer))
    text = "使いにくかった製品は高かった"
    assert restored.build_analyzer()(text) == vectorizer.build_analyzer()(text)
