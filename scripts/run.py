import os
import re
import json
import random
import traceback

from vllm import LLM, SamplingParams


# ============================================================
# 実験設定
# ============================================================

MODEL_NAME = "YOUR_MODEL_NAME"

# 入力JSON
INPUT_DIR = "dataset"

# 出力先
OUTPUT_DIR = "results"

# 処理するファイル
START_NUM = 1
END_NUM = 1800

# 出力JSONLのファイル名
OUTPUT_FILE_NAME = "results.jsonl"


# ============================================================
# LLM設定
# ============================================================

BATCH_SIZE = 20

#reasoning = highの場合は8192
MAX_MODEL_LEN = 4096
MAX_TOKENS = 4096

TEMPERATURE = 0.0
TOP_P = 1.0
REPETITION_PENALTY = 1.10


# ============================================================
# Reasoning設定
# ============================================================

# True  : reasoningを使用
# False : reasoningを使用しない
USE_REASONING = True

# USE_REASONING = True の場合に使用
# モデルが対応している値を指定する
REASONING_EFFORT = "medium"


# ============================================================
# vLLM 初期化
# ============================================================

def init_model():
    """
    vLLMのモデル・tokenizer・SamplingParamsを初期化する。
    """

    llm = LLM(
        model=MODEL_NAME,
        dtype="float16",
        trust_remote_code=True,
        gpu_memory_utilization=0.9,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=BATCH_SIZE,
    )

    tokenizer = llm.get_tokenizer()

    sampling_params = SamplingParams(
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        repetition_penalty=REPETITION_PENALTY,
    )

    return llm, tokenizer, sampling_params


# ============================================================
# Chat Template
# ============================================================

def build_formatted_prompt(
    tokenizer,
    prompt,
):
    """
    LLMに入力するChat Templateを作成する。

    USE_REASONING = True:
        reasoning_effortを指定

    USE_REASONING = False:
        通常のChat Template
    """

    messages = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    if USE_REASONING:

        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=REASONING_EFFORT,
        )

    else:

        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


# ============================================================
# Reasoning部分の抽出
# ============================================================

def extract_reasoning_output(text):
    """
    <think>...</think>形式の出力から、

        analysis
        final

    を分離する。

    <think>タグがない場合は、
    analysis=""、final=text とする。
    """

    if not text:
        return {
            "raw_output": "",
            "analysis": "",
            "final": "",
        }

    # --------------------------------------------------------
    # <think>...</think>
    # --------------------------------------------------------

    match = re.search(
        r"<think>(.*?)</think>",
        text,
        flags=re.DOTALL,
    )

    if match:

        analysis = match.group(1).strip()

        final = re.sub(
            r"<think>.*?</think>",
            "",
            text,
            flags=re.DOTALL,
        ).strip()

        return {
            "raw_output": text,
            "analysis": analysis,
            "final": final,
        }

    # --------------------------------------------------------
    # <think> が閉じられていない場合
    # --------------------------------------------------------

    if "<think>" in text:

        analysis = text.split(
            "<think>",
            1
        )[1].strip()

        return {
            "raw_output": text,
            "analysis": analysis,
            "final": "",
        }

    # --------------------------------------------------------
    # reasoning形式ではない場合
    # --------------------------------------------------------

    return {
        "raw_output": text,
        "analysis": "",
        "final": text.strip(),
    }


# ============================================================
# バッチ生成
# ============================================================

def generate_batch(
    llm,
    tokenizer,
    sampling_params,
    prompts,
):
    """
    複数プロンプトをまとめてLLMに入力する。
    """

    formatted_prompts = [
        build_formatted_prompt(
            tokenizer,
            prompt,
        )
        for prompt in prompts
    ]

    outputs = llm.generate(
        formatted_prompts,
        sampling_params,
    )

    results = []

    for request_output in outputs:

        output = request_output.outputs[0]

        text = output.text.strip()

        parsed = extract_reasoning_output(
            text
        )

        results.append(parsed)

    return results


# ============================================================
# 対話を文字列へ変換
# ============================================================

def format_dialogue_from_rows(rows):
    """
    JSONのutterancesをLLM用の対話形式へ変換する。

    推論時にはspeakerとtextだけを使用する。
    """

    text = ""

    for turn in rows:

        speaker = turn["speaker"]
        utterance = turn["text"]

        text += (
            f"{speaker}: {utterance}\n"
        )

    return text


# ============================================================
# BeliefQ
# ============================================================

def build_beliefq_prompt(
    context,
    question,
    correct_answer,
    wrong_answer,
):
    """
    BeliefQ用プロンプト。

    正解・不正解の選択肢をランダムに入れ替える。
    """

    if random.random() < 0.5:

        label_a = correct_answer
        label_b = wrong_answer

        correct_label = "a"

    else:

        label_a = wrong_answer
        label_b = correct_answer

        correct_label = "b"

    prompt = f"""
今から会話文と質問を与えます。質問の答えのみを出力してください。

{context}
Question: {question}
a. {label_a}
b. {label_b}

a, b のうち正しい解答を選んでください。
'a' または 'b' とだけ解答してください。
"""

    return prompt, correct_label


# ============================================================
# infoQ
# ============================================================

def build_infoq_prompt(
    context,
    information,
    question,
):
    """
    infoQ用プロンプト。

    information.question
    information.answer
    question

    を使用する。
    """

    prompt = f"""
今から会話文と質問を与えます。質問の答えのみを出力してください。
{context}
Information:{information["question"]} {information["answer"]}
Question:{question}
コンマ区切りで出力してください。
Answer:
"""

    return prompt


# ============================================================
# ansQ
# ============================================================

def build_ansq_prompt(
    context,
    target,
    question,
):
    """
    ansQ用プロンプト。

    target
    question

    を使用する。
    """

    prompt = f"""
今から会話文と質問を与えます。質問の答えのみを出力してください。
{context}
Target:{target}
Question:{question}
コンマ区切りで出力してください。
Answer:
"""

    return prompt


# ============================================================
# 1つのJSONから全プロンプトを作成
# ============================================================

def build_sample_prompts(sample):
    """
    1つのJSONから

        beliefQ
        infoQ
        ansQ

    のプロンプトを作成する。

    戻り値:
        prompts
        metadata

    question_id:
        BeliefQ 1～10
        infoQ   11～15
        ansQ    16～20

    fact_id:
        question_blocksのblock_numberに対応
    """

    context = format_dialogue_from_rows(
        sample["utterances"]
    )

    prompts = []
    metadata = []

    # ========================================================
    # BeliefQ
    # ========================================================

    for q in sample.get(
        "beliefQ",
        []
    ):

        prompt, correct_label = (
            build_beliefq_prompt(
                context=context,
                question=q["question"],
                correct_answer=q["correct_answer"],
                wrong_answer=q["wrong_answer"],
            )
        )

        prompts.append(prompt)

        metadata.append({

            "task":
                "beliefQ",

            "question_id":
                q["question_id"],

            "fact_id":
                q["fact_id"],

            "correct_label":
                correct_label,

            "accessibility":
                q.get(
                    "accessibility",
                    "inaccessible",
                ),
        })

    # ========================================================
    # infoQ
    # ========================================================

    for q in sample.get(
        "infoQ",
        []
    ):

        prompt = build_infoq_prompt(
            context=context,
            information=q["information"],
            question=q["question"],
        )

        prompts.append(prompt)

        metadata.append({

            "task":
                "infoQ",

            "question_id":
                q["question_id"],

            "fact_id":
                q["fact_id"],
        })

    # ========================================================
    # ansQ
    # ========================================================

    for q in sample.get(
        "ansQ",
        []
    ):

        prompt = build_ansq_prompt(
            context=context,
            target=q["target"],
            question=q["question"],
        )

        prompts.append(prompt)

        metadata.append({

            "task":
                "ansQ",

            "question_id":
                q["question_id"],

            "fact_id":
                q["fact_id"],
        })

    return prompts, metadata


# ============================================================
# 1つのJSONを推論
# ============================================================

def run_sample(
    sample,
    llm,
    tokenizer,
    sampling_params,
):
    """
    1つのJSONに含まれる全問題を推論する。
    """

    prompts, metadata = (
        build_sample_prompts(sample)
    )

    results = []

    # --------------------------------------------------------
    # BATCH_SIZEごとに推論
    # --------------------------------------------------------

    for start in range(
        0,
        len(prompts),
        BATCH_SIZE,
    ):

        end = start + BATCH_SIZE

        prompt_batch = prompts[
            start:end
        ]

        metadata_batch = metadata[
            start:end
        ]

        output_batch = generate_batch(
            llm=llm,
            tokenizer=tokenizer,
            sampling_params=sampling_params,
            prompts=prompt_batch,
        )

        for meta, output in zip(
            metadata_batch,
            output_batch,
        ):

            result = {

                "task":
                    meta["task"],

                "question_id":
                    meta["question_id"],

                "fact_id":
                    meta["fact_id"],

                "raw_output":
                    output["raw_output"],

                "analysis":
                    output["analysis"],

                "final":
                    output["final"],
            }

            # ------------------------------------------------
            # BeliefQのみ
            # ------------------------------------------------

            if meta["task"] == "beliefQ":

                result[
                    "correct_label"
                ] = meta[
                    "correct_label"
                ]

                result[
                    "accessibility"
                ] = meta[
                    "accessibility"
                ]

            results.append(
                result
            )

    return results


# ============================================================
# JSONLへ1行追加
# ============================================================

def append_jsonl(
    output_path,
    record,
):
    """
    JSONLへ1レコード追加する。
    """

    with open(
        output_path,
        "a",
        encoding="utf-8",
    ) as f:

        f.write(
            json.dumps(
                record,
                ensure_ascii=False,
            )
            + "\n"
        )

        f.flush()


# ============================================================
# main
# ============================================================

def main():

    llm, tokenizer, sampling_params = (
        init_model()
    )

    # --------------------------------------------------------
    # 出力ディレクトリ
    # --------------------------------------------------------

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        OUTPUT_FILE_NAME,
    )

    # --------------------------------------------------------
    # 実験設定表示
    # --------------------------------------------------------

    print(
        "======================================"
    )

    print(
        f"Model: {MODEL_NAME}"
    )

    print(
        f"Reasoning: {USE_REASONING}"
    )

    if USE_REASONING:

        print(
            f"Reasoning effort: "
            f"{REASONING_EFFORT}"
        )

    print(
        f"Temperature: {TEMPERATURE}"
    )

    print(
        f"Max model len: "
        f"{MAX_MODEL_LEN}"
    )

    print(
        f"Max tokens: "
        f"{MAX_TOKENS}"
    )

    print(
        f"Batch size: "
        f"{BATCH_SIZE}"
    )

    print(
        f"Output: {output_path}"
    )

    print(
        "======================================"
    )

    try:

        for num in range(
            START_NUM,
            END_NUM + 1,
        ):

            filename = (
                f"No{num:04d}.json"
            )

            input_path = os.path.join(
                INPUT_DIR,
                filename,
            )

            # ------------------------------------------------
            # ファイル存在確認
            # ------------------------------------------------

            if not os.path.exists(
                input_path
            ):

                print(
                    f"スキップ: {filename}"
                )

                continue

            print(
                f"処理中: {filename}"
            )

            try:

                # ============================================
                # JSON読み込み
                # ============================================

                with open(
                    input_path,
                    "r",
                    encoding="utf-8",
                ) as f:

                    sample = json.load(f)

                # ============================================
                # 推論
                # ============================================

                results = run_sample(
                    sample=sample,
                    llm=llm,
                    tokenizer=tokenizer,
                    sampling_params=sampling_params,
                )

                # ============================================
                # JSONL保存
                # ============================================

                for result in results:

                    record = {

                        "id":
                            sample["id"],

                        "filename":
                            filename,

                        "task":
                            result["task"],

                        "question_id":
                            result[
                                "question_id"
                            ],

                        "fact_id":
                            result[
                                "fact_id"
                            ],

                        "raw_output":
                            result[
                                "raw_output"
                            ],

                        "analysis":
                            result[
                                "analysis"
                            ],

                        "final":
                            result[
                                "final"
                            ],
                    }

                    # ----------------------------------------
                    # BeliefQ
                    # ----------------------------------------

                    if result[
                        "task"
                    ] == "beliefQ":

                        record[
                            "correct_label"
                        ] = result[
                            "correct_label"
                        ]

                        record[
                            "accessibility"
                        ] = result[
                            "accessibility"
                        ]

                    append_jsonl(
                        output_path,
                        record,
                    )

                print(
                    f"完了: {filename} "
                    f"({len(results)} questions)"
                )

            except Exception as e:

                error_record = {

                    "id":
                        num,

                    "filename":
                        filename,

                    "error":
                        repr(e),

                    "traceback":
                        traceback.format_exc(),
                }

                append_jsonl(
                    output_path,
                    error_record,
                )

                print(
                    f"[ERROR] {filename}"
                )

                print(
                    traceback.format_exc()
                )

        print()
        print(
            f"=== {START_NUM} から "
            f"{END_NUM} まで終了 ==="
        )

    except KeyboardInterrupt:

        print()
        print(
            "=== KeyboardInterrupt "
            "(Ctrl+C) により中断 ==="
        )


# ============================================================
# 実行
# ============================================================

if __name__ == "__main__":
    main()
