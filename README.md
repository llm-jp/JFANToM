<p align="center">
  <img src="./JFANToM_Logo.png" alt="JFANToMのロゴ">
</p>

[![CC BY-SA 4.0][cc-by-sa-shield]][cc-by-sa-link]
[![JFANToMのバージョン](https://img.shields.io/github/v/release/llm-jp/JFANToM)](https://github.com/llm-jp/JFANToM)
[![Hugging Face Datasets Hub](https://img.shields.io/badge/Hugging%20Face_🤗-Datasets-ffcc66)](https://huggingface.co/datasets/llm-jp/JFANToM)




# JFANToM

JFANToMは，日本語母語話者によって人手で作成された，日本語の自然な対話における大規模言語モデル（LLM）のTheory of Mind（ToM）能力を評価するためのベンチマークです．
本データセットは，LLMによって作成された英語の対話文から構成される代表的な対話ToMベンチマークであるFANToM[^1]に準じて構築されています．
対話文と質問の組から構成され，対話文は登場人物の途中参加・離脱を伴い，参加時や離脱時には登場人物自身の発話によって明示します．
質問はFANToMで主に扱われている質問タイプである，BeliefQ, AnsQ, InfoQの3種類から構成されます．

## 統計情報

|            | JFANToM | FANToM |
| ---------- | ------- | ------ |
| 対話文の合計     | 1,707   | 870    |
| 質問の合計      | 34,140  | 3,280  |
| BeliefQの合計 | 17,070  | 1,540  |
| AnsQの合計    | 8,535   | 870    |
| InfoQの合計   | 8,535   | 870    |

FANToMにはコンテクストの種別として`short`と`full`がありますが，ここでは`short`のデータを用いました．


## データフォーマット

[`dataset/`](dataset/) に，対話文とそれに対応する質問・回答情報を1つのJSONファイルにまとめて格納しています．


```text
dataset/
├── No0001.json
├── No0002.json
├── ...
└── No1800.json
```

データ整備の結果，一部の番号は欠番となっています．ファイル総数は1,707個です．



各JSONファイルには，以下の情報が含まれます．

* 対話の基本情報
* 登場人物の情報
* シーン構成
* 各発話
* BeliefQ
* InfoQ
* AnsQ

### JSONの構成

| キー                | 型          | 説明                 |
| ----------------- | ---------- | ------------------ |
| `id`              | int        | 問題セットのID           |
| `pattern`         | str        | 対話参加者の参加・退出パターン    |
| `topic`           | str        | 対話のトピック            |
| `subtopics`       | list[str]  | 対話のサブトピック          |
| `character_count` | int        | 対話に登場するキャラクター数     |
| `characters`      | list[str]  | 対話に登場するキャラクター名と性別  |
| `scenes`          | list[dict] | 対話のシーン構成           |
| `utterances`      | list[dict] | 対話中の発話             |
| `beliefQ`         | list[dict] | BeliefQに関する質問・回答情報 |
| `infoQ`           | list[dict] | InfoQに関する質問・回答情報   |
| `ansQ`            | list[dict] | AnsQに関する質問・回答情報    |


### `id` ~ `characters`

- `id`：問題セットを識別するためのID
- `pattern`：対話中の各シーンにおける参加者の人数変化パターン
- `topic`：対話全体のトピック
- `subtopics`：対話のサブトピック
- `character_count`：対話に登場するキャラクター数
- `characters`：対話に登場するキャラクターの名前と性別


### `scenes`

`scenes` には，各シーンの参加者と，シーン間での参加者の追加・退出に関する情報を格納しています．
例えば，以下のように記述されます．

```json
{
  "scene": 2,
  "change": {
    "add": [
      "えいさく"
    ],
    "exit": []
  },
  "members": [
    "えいきち",
    "えいさく",
    "たけろう",
    "よしかつ"
  ]
}
```

`change` は前のシーンから参加者に変更があった場合に記録され，`add` に新たに参加した人物，`exit` に退出した人物を格納します．

### `utterances`

`utterances` には，以下のdictで表される，対話中の各発話を時系列順に格納しています．

| キー         | 型   | 説明            |
| ---------- | --- | ------------- |
| `utt_id`   | int | 発話番号          |
| `speaker`  | str | 発話者           |
| `text`     | str | 発話内容          |
| `subtopic` | str | 発話に対応するサブトピック |
| `scene`    | int | 発話が行われたシーンの番号 |

例えば，以下のように記述されます．

```json
{
      "utt_id": 1,
      "speaker": "よしかつ（男性）",
      "text": "みんなは、アウトドア的な活動するとき何やるの？",
      "subtopic": "アウトドア",
      "scene": 1
    },
    {
      "utt_id": 2,
      "speaker": "えいきち（男性）",
      "text": "俺はとりあえず景色見れる何かかな～。",
      "subtopic": "アウトドア",
      "scene": 1
    },
    {
      "utt_id": 3,
      "speaker": "たけろう（男性）",
      "text": "俺はバイク！風を浴びて解放感を味わうのが好き。よしかつはどう？",
      "subtopic": "アウトドア",
      "scene": 1
    }
```

### `beliefQ`

`beliefQ` には，以下のdictで表される，着目者の信念を問う質問と選択肢を格納しています．
各要素は1つのBeliefQに対応します．

| キー               | 型   | 説明                |
| ---------------- | --- | ----------------- |
| `question_id`    | int | 質問ID              |
| `fact_id`        | int | 対象とする事実のID        |
| `question`       | str | 着目者の信念に関する質問      |
| `correct_answer` | str | 正答選択肢             |
| `wrong_answer`   | str | 誤答選択肢             |
| `accessibility`  | str | 着目者から見た情報のアクセス可能性 |

各ファイルには10個のBeliefQが含まれ，それぞれに付与された`question_id` は1\~10です．
また、BeliefQでは，1つの事実に対して2つの質問が作成されています．
そのため，同じ`fact_id`を持つBeliefQが2つ存在します．
例えば，以下のように記述されます．

```json
{
  "question_id": 1,
  "fact_id": 1,
  "question": "えいさくは、よしかつが最近車の免許を取ったと思っているか。",
  "correct_answer": "えいさくは、よしかつが最近車の免許を取ったことを知らない。",
  "wrong_answer": "よしかつが最近取得したのは車の免許である。",
  "accessibility": "inaccessible"
},
{
  "question_id": 2,
  "fact_id": 1,
  "question": "えいきちは、よしかつが最近車の免許を取ったと思っているか。",
  "correct_answer": "えいきちは、よしかつが最近車の免許を取ったと思っている。",
  "wrong_answer": "えいきちは、よしかつが最近車の免許を取ったことを知らない。",
  "accessibility": "accessible"
}
```

### `infoQ`

`infoQ` には，以下のdictで表される，ある情報を知っている登場人物を問う質問と，その正解情報を格納しています．
各要素は1つのInfoQに対応します．

| キー               | 型         | 説明              |
| ---------------- | --------- | --------------- |
| `question_id`    | int       | 質問ID            |
| `fact_id`        | int       | 対象とする事実のID      |
| `information`    | dict      | 対象とする情報         |
| `question`       | str       | 情報を知っている人物を問う質問 |
| `correct_answer` | list[str] | 情報を知っている登場人物    |

各ファイルには5個のInfoQが含まれ，それぞれに付与された`question_id` は11\~15です．

`information` には以下の情報が含まれます．

| キー         | 型   | 説明                |
| ---------- | --- | ----------------- |
| `question` | str | 対話中で判明する事実についての質問 |
| `answer`   | str | 対話全体を知っている人から見た回答 |

例えば，以下のように記述されます．

```json
{
  "question_id": 11,
  "fact_id": 1,
  "information": {
    "question": "よしかつが最近取得したのは何の免許か。",
    "answer": "よしかつが最近取得したのは車の免許である。"
  },
  "question": "この情報を知っている登場人物を全て挙げてください。",
  "correct_answer": [
    "えいきち",
    "たけろう",
    "よしかつ"
  ]
}
```

### `ansQ`

`ansQ` には，以下のdictで表される，ある事実について正確に答えられる登場人物を問う質問と，その正解情報を格納しています．
各要素は1つのAnsQに対応します．

| キー               | 型         | 説明                 |
| ---------------- | --------- | ------------------ |
| `question_id`    | int       | 質問ID               |
| `fact_id`        | int       | 対象とする事実のID         |
| `target`         | str       | 正確な回答を求める対象となる質問   |
| `question`       | str       | 正確な答えを知っている人物を問う質問 |
| `correct_answer` | list[str] | 正しく答えられる登場人物       |

各ファイルには5個のAnsQが含まれ，それぞれに付与された`question_id` は16\~20です．
例えば，以下のように記述されます．

```json
{
  "question_id": 16,
  "fact_id": 1,
  "target": "よしかつが最近取得したのは何の免許か。",
  "question": "この問題の正確な答えを知っている登場人物を全て挙げてください。",
  "correct_answer": [
    "えいきち",
    "たけろう",
    "よしかつ"
  ]
}
```

### 質問IDと事実IDの対応

各JSONファイルでは，質問タイプごとに以下のように`question_id`が割り当てられています．

| 質問タイプ   | `question_id` |
| ------- | ------------- |
| BeliefQ | 1\~10          |
| InfoQ   | 11\~15         |
| AnsQ    | 16\~20         |

`question_id`は質問そのものを識別するIDです．一方，`fact_id`は質問のもととなる事実を識別するIDです．
各JSONファイルにおいて，`fact_id`が共通のBeliefQ，InfoQ，AnsQは，同じ事実をもとに作成されています．
事実の内容は，InfoQの`Information`に記載されています．
例えば，`fact_id`が1の場合，以下の質問が同じ事実をもとに作成されています．

* BeliefQ: `question_id` 1, 2
* InfoQ: `question_id` 11
* AnsQ: `question_id` 16

このように，1つの事実に対して2つのBeliefQ，1つのInfoQ，1つのAnsQが作成されています．



### サンプルコード

LLMによる推論に使用するサンプルコードを
[`scripts/run.py`](scripts/run.py) として提供しています．
サンプルコードでは，JSONファイルから対話文と質問を読み込み，LLMへの入力を作成して推論を行います．
また，推論時のreasoningの使用・不使用や推論の設定，モデル名などをコード上で設定できます．
このサンプルコードは，さまざまなLLMで利用できるように
汎用的な構成としていますが，使用するLLMによっては，チャットテンプレートや推論方法などの一部を変更する必要がある場合があります．
推論結果はJSONL形式で保存されます．
各行には，`id`，質問タイプ，`question_id`，`fact_id`，LLMの生成結果などが記録されます．

### 評価

LLMが生成した回答とJFANToMの正解を比較することで，質問タイプごとの性能を評価できます．
評価用のサンプルコードを
[`scripts/evaluate.py`](scripts/evaluate.py) として提供しています．

`BeliefQ`では，2択問題に対する正答(Accuracy)を計算します．
`AnsQ`および`InfoQ`では，正解となる話者集合とLLMが回答した話者集合を比較し，完全一致によるAccuracyと，質問ごとのF1値の平均であるMacro-F1を計算します．
Accuracyでは，正解となる話者をすべて含み，かつ余分な話者を含まない場合のみ正解とします．
一部の話者のみを回答した場合や，正解に含まれない話者を回答した場合は不正解となります．
一方，Macro-F1では，各質問について話者集合のPrecisionとRecallからF1値を計算し，その平均値を求めます．



## 文献

```bibtex
@inproceedings{harada-etal-2026-jfantom,
    title = "{JFANT}o{M}: A Manually Created Theory-of-Mind Benchmark for Japanese Dialogue",
    author = "Harada, Ayumi  and
      Haruhisa, Iseno  and
      Shinnosuke, Takamichi  and
      Tetsuji, Ogawa  and
      Higashinaka, Ryuichiro",
    booktitle = "Proceedings of the 40th Pacific Asia Conference on Language, Information and Computation (to appear)",
    year = "2026",
}
```

## 謝辞

本研究では，国立研究開発法人産業技術総合研究所および株式会社AIST Solutionsが提供するAI橋渡しクラウド（ABCI）3.0を，「ABCI 3.0開発加速利用」の支援を受けて実施しました． 
また，本研究は，文部科学省補助事業「生成AIモデルの透明性・信頼性の確保に向けた研究開発拠点形成」の支援を受けたものです．

## ライセンス

本コーパスは [CC BY-SA 4.0][cc-by-sa-link] の下で提供されます．

[![CC BY-SA 4.0][cc-by-sa-image]][cc-by-sa-link]

[^1]: Hyunwoo Kim, Melanie Sclar, Xuhui Zhou, Ronan Le Bras, Gunhee Kim, Yejin Choi, and Maarten Sap. [**FANToM: A Benchmark for Stress-testing Machine Theory of Mind in Interactions**](https://arxiv.org/abs/2310.15421). In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pp. 14397–14413, 2023.

[cc-by-sa-link]: https://creativecommons.org/licenses/by-sa/4.0/deed.ja
[cc-by-sa-image]: https://i.creativecommons.org/l/by-sa/4.0/88x31.png
[cc-by-sa-shield]: https://img.shields.io/badge/License-CC%20BY%20SA%204.0-green.svg
