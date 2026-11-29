# bertopic-ja

日本語の文書から、どんなトピックが話されているかを探索するなら [BERTopic](https://github.com/MaartenGr/BERTopic) です。埋め込み、UMAP、HDBSCAN、c-TF-IDF という今の探索的トピックモデルの手順を、日本語のトピック語が単語になる状態で始められます。

公式のトークナイザは空白で区切るため、分かち書きしない日本語では機能しません。トピック名が単語ではなく、文のかたまりになります。このパッケージはそこを Sudachi に置き換えた入口です。公式 BERTopic のサブプロジェクトではありません。手法と実装の本体は Maarten Grootendorst の BERTopic（論文: [arXiv:2203.05794](https://arxiv.org/abs/2203.05794)）です。

## 0.2.0

既定の `pos` は名詞・形容詞・動詞・形状詞です。

## インストール

```bash
uv add bertopic-ja
```

```bash
pip install bertopic-ja
```

## 使い方

```python
from bertopic_ja import BERTopic

topic_model = BERTopic()
topics, probs = topic_model.fit_transform(docs)
topic_model.get_topic_info()
```

何も指定しないときの埋め込みは、BERTopic の `language="multilingual"`（`paraphrase-multilingual-MiniLM-L12-v2`）です。トピック語は Sudachi（分割モード C）の名詞・形容詞・動詞・形状詞です。動詞と形容詞は正規化形で、活用を戻して出します。「使った」は「使う」、「高かった」は「高い」、「使いにくかった」は「使いにくい」です。可能動詞は Sudachi の正規化に合わせます。「書ける」は「書く」です。「丁寧」「簡単」「静か」のような形状詞も出します。品詞は `pos` で指定します。`pos=["名詞"]` とすると名詞だけになります。

仮名だけの1文字、記号だけの1文字、代名詞、数詞は出しません。漢字1文字は出します。「えー」「まあ」のようなフィラーはトピック語から外し、本文には残します。「あの本」の「あの」は消しません。`protect` に入れた語は、フィラーや仮名1文字でも残します。「見る」「こと」のような語は、初期値では残します。外すときは `exclude` か `stopwords` に、正規化形か表層か辞書形を書きます。表示は「為る」「有る」のような正規化形です。出ている表記は `get_topic_info()` で確認します。

トピックの粗さは `min_topic_size` です。UMAP と HDBSCAN は自分で組みません。学習済みモデルは `save` と `BERTopic.load` で戻せます。pickle と safetensors のどちらでも、`exclude`、`protect`、`fillers`、`pos`、`stopwords` は残ります。safetensors で読むときは、学習に使った埋め込みを `embedding_model` に渡します。

```python
topic_model = BERTopic(min_topic_size=8)
```

## 出てきた語を調整する

トピック語から外すだけなら、埋め込みはやり直しません。

```python
topic_model.exclude("天気", "気温")
topic_model.suggest()
topic_model.explain("このレシピって作ったことあります？")
topic_model.preview_exclude(["天気"])
```

クラスタの数や粗さを変えるときは、保存してある埋め込みで学習し直します。

```python
topic_model.refit(min_topic_size=8)
topic_model.refit(nr_topics=15)
```

本文からフィラーを消すとクラスタが変わるので、初期値では消しません。消すときだけ `fillers=` を渡します。

```python
topic_model = BERTopic(fillers=["えー", "あのー"])
```

品詞を変えるとき、最初から語を外すときは、次のように渡します。

```python
# 名詞だけにする
topic_model = BERTopic(pos=["名詞"])
# 出てくる形を指定して外す。する の正規化形は 為る
topic_model = BERTopic(stopwords=["こと", "為る"])
topic_model.exclude("見る")
```

別の埋め込みモデルにするときは、名前を一つ渡します。

```python
topic_model = BERTopic(embedding_model="cl-nagoya/ruri-v3-310m")
```

## 設定ファイル

引数と YAML は同じ項目です。両方あるときは引数が優先されます。

```yaml
min_topic_size: 10
nr_topics: auto
reduce_outliers: true
embedding_model: null
exclude:
  - 天気
protect:
  - レシピ
fillers: []
pos:
  - 名詞
  - 形容詞
  - 動詞
  - 形状詞
stopwords: []
```

`stopwords` を書かないときも空です。書いた語だけを外します。

```python
topic_model = BERTopic.from_yaml("config.yaml", min_topic_size=8)
topic_model.to_yaml("config.yaml")
```

## TIPS

初期値のまま使うときの足し方です。語のリストは任意で、指定しない限り外れません。

### 機能語を外す

「する」「ある」「なる」「いる」「こと」は残ります。外すときは、出てくる正規化形を `exclude` か `stopwords` に書きます。

| 文中 | 出てくる形 |
| --- | --- |
| する、した | 為る |
| ある、あった | 有る |
| なる、なった | 成る |
| いる、いた | 居る |
| こと | こと |
| もの | 物 |
| ため | 為 |

「もの」は「物」、「ため」は「為」と出ます。どちらも漢字1文字です。外すときはその表記を書きます。

```python
topic_model.exclude("為る", "有る", "成る", "居る", "こと", "物", "為")
```

```python
topic_model = BERTopic(
    stopwords=["為る", "有る", "成る", "居る", "こと", "物", "為"]
)
```

```yaml
exclude:
  - 為る
  - 有る
  - 成る
  - 居る
  - こと
  - 物
  - 為
```

`stopwords` に同じ語を書いても同じです。

### 名詞だけにする

```python
topic_model = BERTopic(pos=["名詞"])
```

```yaml
pos:
  - 名詞
```

文書が少ないときは、名詞だけ（`pos` で絞る）も試せます。

### 外す語を見てから決める

`fit_transform` のあと、`suggest()` で多くのトピックに出る語を見ます。`preview_exclude` は設定を変えずに、外したあとのトピック語を返します。決めたら `exclude` します。語を外すのに `refit` は要りません。`refit` は `min_topic_size` や `nr_topics` でクラスタの粗さだけを変えます。

```python
topic_model.suggest()
topic_model.preview_exclude(["為る", "こと"])
topic_model.exclude("為る", "こと")
topic_model.refit(min_topic_size=8)
```

### 除外は出てくる形で書く

Sudachi の正規化形のため、トピック語の表示は「為る」「有る」のような漢字表記になります。`exclude`、`protect`、`stopwords` は、その正規化形と、文中の表層と、辞書形のどれかに一致すれば効きます。「しました」の表示は「為る」で、辞書形は「する」なので、`exclude("する")` でも外れます。どの表記が出ているかは `get_topic_info()` を見てください。LLM に除外語を調整させるときも、その結果と、表示が正規化形になる前提を渡してください。

動詞と形容詞は正規化形です。「見た」は「見る」、「高かった」は「高い」、「した」は「為る」です。`exclude` と `stopwords` にはその形を書きます。

## 公式との違い

公式の `BERTopic(language="multilingual")` は日本語の文をベクトルにできます。トピック語を作るトークナイザは英語向けの空白区切りのままで、日本語では単語に切れません。このパッケージはそのトークナイザを Sudachi に置き換え、品詞とストップワードを設定にし、語の除外とクラスタの再調整をメソッドにしています。

分類器でも、特定の業界向けの分析パイプラインでもありません。ラベルの付いていない文書から話題を探すためのものです。
