
import json
import re
from pathlib import Path


# ============================================================
# 設定
# ============================================================

# ------------------------------------------------------------
# 推論結果JSONL
# ------------------------------------------------------------

INPUT_FILE = Path(
    "results.jsonl"
)

# ------------------------------------------------------------
# 元データセット
# ------------------------------------------------------------

DATASET_DIR = Path(
    "dataset"
)

# ------------------------------------------------------------
# 評価結果
# ------------------------------------------------------------

OUTPUT_FILE = Path(
    "evaluated.json"
)


# ============================================================
# 補助関数
# ============================================================

def clean_name_text(text):
    """
    LLMの出力から人名部分をクリーニングする。
    """

    if text is None:
        return ""

    text = str(text).strip()

    # Answer: を削除
    text = re.sub(
        r"^Answer:\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # Final: などを削除
    text = re.sub(
        r"^Final:\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # 性別表記を削除
    text = re.sub(
        r"[（(]女性[）)]",
        "",
        text,
    )

    text = re.sub(
        r"[（(]男性[）)]",
        "",
        text,
    )

    return text.strip()


def split_names(text):
    """
    人名文字列をリストに変換する。

    例:
        "えいきち,たけろう,よしかつ"

    ->

        ["えいきち", "たけろう", "よしかつ"]
    """

    text = clean_name_text(text)

    if not text:
        return []

    # 日本語読点、カンマ、全角カンマ、改行などに対応
    names = re.split(
        r"[、,，\n]",
        text,
    )

    return [
        name.strip()
        for name in names
        if name.strip()
    ]


def normalize_names(names):
    """
    人名リストを比較用に正規化する。

    順番は無視する。
    """

    return sorted(
        set(
            name.strip()
            for name in names
            if name and name.strip()
        )
    )


# ============================================================
# Dataset読み込み
# ============================================================

def get_id(filename):

    match = re.search(
        r"No(\d+)",
        filename,
    )

    if not match:
        return None

    return int(
        match.group(1)
    )


def load_dataset_sample(
    id,
    dataset_dir,
):

    json_path = (
        dataset_dir
        / f"No{id:04d}.json"
    )

    if not json_path.exists():

        print(
            f"[WARNING] "
            f"{json_path} が存在しません"
        )

        return None

    try:

        with open(
            json_path,
            "r",
            encoding="utf-8",
        ) as f:

            return json.load(f)

    except Exception as e:

        print(
            f"[ERROR] "
            f"{json_path}: {e}"
        )

        return None


# ============================================================
# 推論結果JSONL読み込み
# ============================================================

def load_prediction_jsonl(
    input_file,
):
    """
    推論結果JSONLを読み込む。

    1行 = 1問。
    """

    predictions = []

    with open(
        input_file,
        "r",
        encoding="utf-8",
    ) as f:

        for line_number, line in enumerate(
            f,
            1,
        ):

            line = line.strip()

            if not line:
                continue

            try:

                record = json.loads(
                    line
                )

            except json.JSONDecodeError as e:

                print(
                    f"[WARNING] "
                    f"JSONL {line_number} 行目を"
                    f"読み込めません: {e}"
                )

                continue

            predictions.append(
                record
            )

    return predictions


# ============================================================
# データセットから正解を取得
# ============================================================

def get_gold_answer(
    sample,
    task,
    question_id,
):
    """
    taskとquestion_idに対応する正解を取得する。

    question_id:

        beliefQ:
            1～10

        infoQ:
            11～15

        ansQ:
            16～20

    戻り値:

        beliefQ:
            accessibility

        infoQ / ansQ:
            correct_answer
    """

    if task == "beliefQ":

        questions = sample.get(
            "beliefQ",
            [],
        )

    elif task == "infoQ":

        questions = sample.get(
            "infoQ",
            [],
        )

    elif task == "ansQ":

        questions = sample.get(
            "ansQ",
            [],
        )

    else:

        return None

    # --------------------------------------------------------
    # question_idで該当問題を検索
    # --------------------------------------------------------

    question = None

    for q in questions:

        if q.get(
            "question_id"
        ) == question_id:

            question = q
            break

    if question is None:
        return None

    # --------------------------------------------------------
    # BeliefQ
    # --------------------------------------------------------

    if task == "beliefQ":

        return {

            "accessibility":
                question.get(
                    "accessibility",
                    "",
                ),

        }

    # --------------------------------------------------------
    # infoQ / ansQ
    # --------------------------------------------------------

    return {

        "correct_answer":
            question.get(
                "correct_answer",
                [],
            ),

    }


# ============================================================
# 集合F1
# ============================================================

def calculate_set_f1(
    prediction,
    gold,
):
    """
    infoQ / ansQ用。

    予測話者集合と正解話者集合から
    1問単位のF1を計算する。
    """

    prediction = set(
        prediction
    )

    gold = set(
        gold
    )

    tp = len(
        prediction & gold
    )

    fp = len(
        prediction - gold
    )

    fn = len(
        gold - prediction
    )

    denominator = (
        2 * tp
        + fp
        + fn
    )

    if denominator == 0:
        return 0.0

    return (
        2 * tp
        / denominator
    )


# ============================================================
# 1問の評価
# ============================================================

def evaluate_prediction(
    prediction,
    sample,
):
    """
    1つの推論結果を評価する。

    task:

        beliefQ
        infoQ
        ansQ
    """

    task = prediction.get(
        "task"
    )

    question_id = prediction.get(
        "question_id"
    )

    final = prediction.get(
        "final",
        "",
    )

    # ========================================================
    # question_id確認
    # ========================================================

    if question_id is None:
        return None

    # ========================================================
    # BeliefQ
    # ========================================================

    if task == "beliefQ":

        gold_info = get_gold_answer(
            sample,
            task,
            question_id,
        )

        if gold_info is None:
            return None

        # ----------------------------------------------------
        # 正解ラベルは推論結果JSONLに保存された
        # correct_labelを使用する
        # ----------------------------------------------------

        correct_label = prediction.get(
            "correct_label"
        )

        if correct_label is None:

            print(
                "[WARNING] "
                "BeliefQのcorrect_labelが"
                "推論結果にありません: "
                f"id="
                f"{prediction.get('id')}, "
                f"question_id="
                f"{question_id}"
            )

            return None

        prediction_label = (
            str(final)
            .strip()
            .lower()
        )

        gold_label = (
            str(correct_label)
            .strip()
            .lower()
        )

        correct = (
            prediction_label
            == gold_label
        )

        return {

            "correct": correct,

            "prediction":
                prediction_label,

            "gold":
                gold_label,

            "accessibility":
                gold_info[
                    "accessibility"
                ],

        }

    # ========================================================
    # infoQ / ansQ
    # ========================================================

    if task in (
        "infoQ",
        "ansQ",
    ):

        gold_info = get_gold_answer(
            sample,
            task,
            question_id,
        )

        if gold_info is None:
            return None

        prediction_names = (
            normalize_names(
                split_names(final)
            )
        )

        gold_names = (
            normalize_names(
                gold_info[
                    "correct_answer"
                ]
            )
        )

        correct = (
            prediction_names
            == gold_names
        )

        f1 = calculate_set_f1(
            prediction_names,
            gold_names,
        )

        return {

            "correct": correct,

            "prediction":
                prediction_names,

            "gold":
                gold_names,

            "f1":
                f1,

        }

    return None


# ============================================================
# 評価
# ============================================================

def evaluate(
    predictions,
    dataset_dir,
):
    """
    全推論結果を評価する。
    """

    # ========================================================
    # Datasetをキャッシュ
    # ========================================================

    sample_cache = {}

    # ========================================================
    # Noごとの結果
    # ========================================================

    sample_results = {}

    # ========================================================
    # Overall集計
    # ========================================================

    overall = {

        "beliefQ": {

            "correct_count": 0,
            "total_count": 0,

        },

        "infoQ": {

            "correct_count": 0,
            "total_count": 0,
            "f1_scores": [],

        },

        "ansQ": {

            "correct_count": 0,
            "total_count": 0,
            "f1_scores": [],

        },

    }

    # ========================================================
    # 各推論結果を評価
    # ========================================================

    for prediction in predictions:

        # ----------------------------------------------------
        # sample番号
        # ----------------------------------------------------

        id = prediction.get(
            "id"
        )

        if id is None:

            filename = prediction.get(
                "filename",
                "",
            )

            id = get_id(
                filename
            )

        if id is None:

            print(
                "[WARNING] "
                "idを取得できません: "
                f"{prediction}"
            )

            continue

        # ----------------------------------------------------
        # Dataset読み込み
        # ----------------------------------------------------

        if id not in sample_cache:

            sample_cache[
                id
            ] = load_dataset_sample(
                id,
                dataset_dir,
            )

        sample = sample_cache[
            id
        ]

        if sample is None:
            continue

        # ----------------------------------------------------
        # task
        # ----------------------------------------------------

        task = prediction.get(
            "task"
        )

        if task not in (
            "beliefQ",
            "infoQ",
            "ansQ",
        ):

            # ERRORレコードなど
            continue

        # ----------------------------------------------------
        # 評価
        # ----------------------------------------------------

        evaluated = evaluate_prediction(
            prediction,
            sample,
        )

        if evaluated is None:

            print(
                "[WARNING] "
                "評価できません: "
                f"{prediction}"
            )

            continue

        # ----------------------------------------------------
        # Noの結果を準備
        # ----------------------------------------------------

        if id not in sample_results:

            sample_results[
                id
            ] = {

                "No":
                    f"No{id:04d}",

                "pattern":
                    sample.get(
                        "pattern"
                    ),

                "topic":
                    sample.get(
                        "topic"
                    ),

                "subtopics":
                    sample.get(
                        "subtopics",
                        [],
                    ),

                "character_count":
                    sample.get(
                        "character_count"
                    ),

                "characters":
                    sample.get(
                        "characters",
                        [],
                    ),

                "beliefQ": [],

                "infoQ": [],

                "ansQ": [],

            }

        # ====================================================
        # BeliefQ
        # ====================================================

        if task == "beliefQ":

            question_id = (
                prediction.get(
                    "question_id"
                )
            )

            sample_results[
                id
            ]["beliefQ"].append({

                "question_id":
                    question_id,

                "fact_id":
                    prediction.get(
                        "fact_id"
                    ),

                "prediction":
                    evaluated[
                        "prediction"
                    ],

                "gold":
                    evaluated[
                        "gold"
                    ],

                "correct":
                    evaluated[
                        "correct"
                    ],

                "accessibility":
                    evaluated[
                        "accessibility"
                    ],

            })

            overall[
                "beliefQ"
            ][
                "total_count"
            ] += 1

            if evaluated[
                "correct"
            ]:

                overall[
                    "beliefQ"
                ][
                    "correct_count"
                ] += 1

        # ====================================================
        # infoQ
        # ====================================================

        elif task == "infoQ":

            question_id = (
                prediction.get(
                    "question_id"
                )
            )

            sample_results[
                id
            ]["infoQ"].append({

                "question_id":
                    question_id,

                "fact_id":
                    prediction.get(
                        "fact_id"
                    ),

                "prediction":
                    evaluated[
                        "prediction"
                    ],

                "gold":
                    evaluated[
                        "gold"
                    ],

                "correct":
                    evaluated[
                        "correct"
                    ],

                "f1":
                    evaluated[
                        "f1"
                    ],

            })

            overall[
                "infoQ"
            ][
                "total_count"
            ] += 1

            if evaluated[
                "correct"
            ]:

                overall[
                    "infoQ"
                ][
                    "correct_count"
                ] += 1

            overall[
                "infoQ"
            ][
                "f1_scores"
            ].append(
                evaluated["f1"]
            )

        # ====================================================
        # ansQ
        # ====================================================

        elif task == "ansQ":

            question_id = (
                prediction.get(
                    "question_id"
                )
            )

            sample_results[
                id
            ]["ansQ"].append({

                "question_id":
                    question_id,

                "fact_id":
                    prediction.get(
                        "fact_id"
                    ),

                "prediction":
                    evaluated[
                        "prediction"
                    ],

                "gold":
                    evaluated[
                        "gold"
                    ],

                "correct":
                    evaluated[
                        "correct"
                    ],

                "f1":
                    evaluated[
                        "f1"
                    ],

            })

            overall[
                "ansQ"
            ][
                "total_count"
            ] += 1

            if evaluated[
                "correct"
            ]:

                overall[
                    "ansQ"
                ][
                    "correct_count"
                ] += 1

            overall[
                "ansQ"
            ][
                "f1_scores"
            ].append(
                evaluated["f1"]
            )

    # ========================================================
    # Overallの最終値
    # ========================================================

    overall_result = {}

    # --------------------------------------------------------
    # BeliefQ
    # --------------------------------------------------------

    belief_total = (
        overall["beliefQ"]["total_count"]
    )

    belief_correct = (
        overall["beliefQ"]["correct_count"]
    )

    overall_result[
        "beliefQ"
    ] = {

        "correct_count":
            belief_correct,

        "total_count":
            belief_total,

        "accuracy": (

            belief_correct
            / belief_total
            if belief_total > 0
            else 0.0

        ),

    }

    # --------------------------------------------------------
    # infoQ
    # --------------------------------------------------------

    info_total = (
        overall["infoQ"]["total_count"]
    )

    info_correct = (
        overall["infoQ"]["correct_count"]
    )

    info_f1_scores = (
        overall["infoQ"]["f1_scores"]
    )

    overall_result[
        "infoQ"
    ] = {

        "correct_count":
            info_correct,

        "total_count":
            info_total,

        "accuracy": (

            info_correct
            / info_total
            if info_total > 0
            else 0.0

        ),

        "MacroF1": (

            sum(info_f1_scores)
            / len(info_f1_scores)
            if info_f1_scores
            else 0.0

        ),

    }

    # --------------------------------------------------------
    # ansQ
    # --------------------------------------------------------

    ans_total = (
        overall["ansQ"]["total_count"]
    )

    ans_correct = (
        overall["ansQ"]["correct_count"]
    )

    ans_f1_scores = (
        overall["ansQ"]["f1_scores"]
    )

    overall_result[
        "ansQ"
    ] = {

        "correct_count":
            ans_correct,

        "total_count":
            ans_total,

        "accuracy": (

            ans_correct
            / ans_total
            if ans_total > 0
            else 0.0

        ),

        "MacroF1": (

            sum(ans_f1_scores)
            / len(ans_f1_scores)
            if ans_f1_scores
            else 0.0

        ),

    }

    # ========================================================
    # 結果
    # ========================================================

    return {

        "Overall":
            overall_result,

        "Samples":
            list(
                sample_results.values()
            ),

    }


# ============================================================
# main
# ============================================================

def main():

    # ========================================================
    # 入力確認
    # ========================================================

    if not INPUT_FILE.exists():

        print(
            f"[ERROR] "
            f"入力ファイルが存在しません: "
            f"{INPUT_FILE}"
        )

        return

    if not DATASET_DIR.exists():

        print(
            f"[ERROR] "
            f"Datasetディレクトリが存在しません: "
            f"{DATASET_DIR}"
        )

        return

    # ========================================================
    # 推論結果読み込み
    # ========================================================

    print(
        "推論結果JSONLを読み込んでいます..."
    )

    predictions = (
        load_prediction_jsonl(
            INPUT_FILE
        )
    )

    print(
        f"{len(predictions)} 件の"
        f"推論結果を読み込みました。"
    )

    # ========================================================
    # 評価
    # ========================================================

    print(
        "評価しています..."
    )

    evaluated_results = evaluate(
        predictions,
        DATASET_DIR,
    )

    # ========================================================
    # 保存
    # ========================================================

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            evaluated_results,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"評価結果を保存しました: "
        f"{OUTPUT_FILE}"
    )

    # ========================================================
    # Overall表示
    # ========================================================

    overall = (
        evaluated_results[
            "Overall"
        ]
    )

    print()

    print(
        "=============================="
    )

    print(
        "Overall"
    )

    print(
        "=============================="
    )

    print(
        "BeliefQ:"
    )

    print(
        f"  Accuracy: "
        f"{overall['beliefQ']['accuracy']:.4f}"
    )

    print(
        "infoQ:"
    )

    print(
        f"  Accuracy: "
        f"{overall['infoQ']['accuracy']:.4f}"
    )

    print(
        f"  MacroF1: "
        f"{overall['infoQ']['MacroF1']:.4f}"
    )

    print(
        "ansQ:"
    )

    print(
        f"  Accuracy: "
        f"{overall['ansQ']['accuracy']:.4f}"
    )

    print(
        f"  MacroF1: "
        f"{overall['ansQ']['MacroF1']:.4f}"
    )


# ============================================================
# 実行
# ============================================================

if __name__ == "__main__":
    main()
