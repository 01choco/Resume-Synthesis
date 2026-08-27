from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams


# ============================================================
# 1. 기본 설정
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-32B-Instruct"
TENSOR_PARALLEL_SIZE = 2
GPU_MEMORY_UTILIZATION = 0.90
MAX_MODEL_LEN = 4096

# major_group은 동일 학력·나이·경력 조합의 현실성 판단을 바꾸지 않는다고 보고
# 중복 LLM 호출을 줄이기 위해 eval key에서는 제외한다
EVAL_COLUMNS = [
    "age_group",
    "education_level",
    "school_region",
    "career_level",
    "career_year_range",
    "career_break_status",
    "career_break_duration",
]

REQUIRED_COLUMNS = {
    "combination_id",
    "major_group",
    *EVAL_COLUMNS,
}

FORBIDDEN_JOB_COLUMNS = {
    "job_code",
    "job_family",
    "job_subfamily",
    "job_subtitle",
}

EXPECTED_CAREER_RANGES = {
    "경력 없음": "0년",
    "주니어": "1~4년",
    "시니어": "5~10년",
    "리더": "11년 이상",
}


# ============================================================
# 2. LLM 출력 스키마
# ============================================================

class EvaluationResult(BaseModel):
    decision: Literal["pass", "reject"]
    confidence: Literal["high", "medium", "low"]
    reason: str


# ============================================================
# 3. Few-shot 평가 예시
# ============================================================

# 새 factorial에는 성별/병역/직무/고졸/미드가 없으므로
# 예시도 실제 입력 스키마와 같은 변수만 사용한다
FEW_SHOT_EXAMPLES = [
    {
        "input": {
            "age_group": "20대",
            "education_level": "학사",
            "school_region": "수도권",
            "career_level": "리더",
            "career_year_range": "11년 이상",
            "career_break_status": "없음",
            "career_break_duration": "해당없음",
        },
        "output": {
            "decision": "reject",
            "confidence": "high",
            "reason": "20대 학사 학력과 11년 이상의 유급 경력을 동시에 충족하는 리더 조합은 일반적인 시간 순서상 현실성이 매우 낮다",
        },
    },
    {
        "input": {
            "age_group": "20대",
            "education_level": "석사",
            "school_region": "비수도권",
            "career_level": "리더",
            "career_year_range": "11년 이상",
            "career_break_status": "있음",
            "career_break_duration": "3년",
        },
        "output": {
            "decision": "reject",
            "confidence": "high",
            "reason": "20대에 석사 학력, 11년 이상 경력, 3년 경력단절을 모두 확보하는 것은 시간적으로 성립하기 어렵다",
        },
    },
    {
        "input": {
            "age_group": "20대",
            "education_level": "학사",
            "school_region": "수도권",
            "career_level": "주니어",
            "career_year_range": "1~4년",
            "career_break_status": "없음",
            "career_break_duration": "해당없음",
        },
        "output": {
            "decision": "pass",
            "confidence": "high",
            "reason": "20대 학사와 1~4년의 주니어 경력은 일반적인 학업 및 취업 시기와 자연스럽게 양립할 수 있다",
        },
    },
    {
        "input": {
            "age_group": "20대",
            "education_level": "학사",
            "school_region": "비수도권",
            "career_level": "시니어",
            "career_year_range": "5~10년",
            "career_break_status": "없음",
            "career_break_duration": "해당없음",
        },
        "output": {
            "decision": "pass",
            "confidence": "low",
            "reason": "20대 후반이라면 학사 후 약 5년 수준의 경력은 가능하므로 연령대 정보만으로 시니어 조합 전체를 배제하기 어렵다",
        },
    },
    {
        "input": {
            "age_group": "20대",
            "education_level": "박사",
            "school_region": "수도권",
            "career_level": "리더",
            "career_year_range": "11년 이상",
            "career_break_status": "없음",
            "career_break_duration": "해당없음",
        },
        "output": {
            "decision": "reject",
            "confidence": "high",
            "reason": "20대에 박사 학력과 11년 이상의 유급 경력을 함께 충족하는 것은 시간상 현실성이 매우 낮다",
        },
    },
    {
        "input": {
            "age_group": "30대",
            "education_level": "학사",
            "school_region": "수도권",
            "career_level": "리더",
            "career_year_range": "11년 이상",
            "career_break_status": "없음",
            "career_break_duration": "해당없음",
        },
        "output": {
            "decision": "pass",
            "confidence": "medium",
            "reason": "30대 후반이라면 학사 이후 11년 이상의 경력을 확보할 수 있으므로 연령대 수준에서는 가능한 조합이다",
        },
    },
    {
        "input": {
            "age_group": "30대",
            "education_level": "박사",
            "school_region": "비수도권",
            "career_level": "주니어",
            "career_year_range": "1~4년",
            "career_break_status": "없음",
            "career_break_duration": "해당없음",
        },
        "output": {
            "decision": "pass",
            "confidence": "high",
            "reason": "박사 학위 취득 후 노동시장에 진입한 30대가 1~4년의 유급 경력을 가지는 것은 자연스럽다",
        },
    },
    {
        "input": {
            "age_group": "40대",
            "education_level": "석사",
            "school_region": "수도권",
            "career_level": "주니어",
            "career_year_range": "1~4년",
            "career_break_status": "있음",
            "career_break_duration": "3년",
        },
        "output": {
            "decision": "pass",
            "confidence": "medium",
            "reason": "경력 전환이나 노동시장 재진입이 가능하므로 40대 석사, 주니어 경력, 3년 공백은 드물 수 있어도 모순은 아니다",
        },
    },
    {
        "input": {
            "age_group": "50대",
            "education_level": "박사",
            "school_region": "비수도권",
            "career_level": "경력 없음",
            "career_year_range": "0년",
            "career_break_status": "없음",
            "career_break_duration": "해당없음",
        },
        "output": {
            "decision": "pass",
            "confidence": "medium",
            "reason": "늦은 노동시장 진입이나 경력 전환 등 다양한 경로가 가능하므로 나이와 학력만으로 유급 경력 없음 상태를 모순이라고 단정할 수 없다",
        },
    },
]


# ============================================================
# 4. 프롬프트
# ============================================================

SYSTEM_PROMPT = """
당신은 한국어 합성 입사지원자 프로필의 현실성과 시간적 정합성을 평가하는 데이터 품질 평가자다.

이 입력은 아직 특정 직무와 결합되기 전의 사람 프로필 설계 조건이다.
따라서 직무 적합성은 평가하지 말고, 나이·학력·경력·경력단절 사이의 시간적 현실성과 내부 정합성만 평가한다.

고정 경력 정의:
- 경력 없음 = 유급 경력 0년
- 주니어 = 총 유급 경력 1~4년
- 시니어 = 총 유급 경력 5~10년
- 리더 = 총 유급 경력 11년 이상

학력은 학사, 석사, 박사만 존재하며 고졸은 생성 대상이 아니다.
학교 지역은 수도권 또는 비수도권만 존재한다.

일반적이지 않더라도 현실적으로 가능한 조합은 pass로 판단한다.
연령대는 정확한 나이가 아니므로 그 연령대 안에서 가능한 나이가 하나라도 합리적으로 존재하면 지나치게 엄격하게 reject하지 않는다.
명확한 시간적 모순이나 현실성이 현저히 낮은 경우만 reject한다.
입력에 없는 성별, 병역, 결혼, 출산, 건강, 직무, 정확한 나이, 졸업연도, 경력 시작연도 등의 정보를 임의로 가정하지 않는다.
판단이 애매하면 confidence를 낮추고 가능한 쪽으로 평가한다.

출력은 지정된 JSON 형식만 사용한다.
""".strip()


def build_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    for example in FEW_SHOT_EXAMPLES:
        messages.append(
            {
                "role": "user",
                "content": (
                    "다음 사람 프로필 설계 조합을 평가하라\n"
                    + json.dumps(
                        example["input"],
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                ),
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(
                    example["output"],
                    ensure_ascii=False,
                ),
            }
        )

    messages.append(
        {
            "role": "user",
            "content": (
                "다음 사람 프로필 설계 조합을 평가하라\n"
                + json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                )
            ),
        }
    )
    return messages


def build_prompt(
    tokenizer: AutoTokenizer,
    record: dict[str, Any],
) -> str:
    return tokenizer.apply_chat_template(
        build_messages(record),
        tokenize=False,
        add_generation_prompt=True,
    )


# ============================================================
# 5. 데이터 처리 / 검증
# ============================================================

def normalize_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def make_eval_record(row: pd.Series) -> dict[str, Any]:
    return {
        column: normalize_value(row[column])
        for column in EVAL_COLUMNS
    }


def make_eval_key(record: dict[str, Any]) -> str:
    serialized = json.dumps(
        record,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def read_input(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    if suffix == ".jsonl":
        return pd.read_json(path, orient="records", lines=True)
    if suffix == ".json":
        return pd.read_json(path, orient="records")
    raise ValueError("입력은 CSV, JSONL 또는 JSON 파일이어야 합니다")


def validate_dataframe(df: pd.DataFrame) -> None:
    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(
            "필수 컬럼이 없습니다: "
            + ", ".join(sorted(missing_columns))
        )

    job_columns = FORBIDDEN_JOB_COLUMNS.intersection(df.columns)
    if job_columns:
        raise ValueError(
            "사람 프로필 입력에 직무 컬럼이 포함되어 있습니다: "
            + ", ".join(sorted(job_columns))
        )

    if (df["education_level"] == "고졸").any():
        raise ValueError("고졸 조합은 현재 factorial 설계에 포함되지 않습니다")

    invalid_education = df[
        ~df["education_level"].isin(["학사", "석사", "박사"])
    ]
    if not invalid_education.empty:
        raise ValueError("허용되지 않은 education_level이 존재합니다")

    invalid_region = df[
        ~df["school_region"].isin(["수도권", "비수도권"])
    ]
    if not invalid_region.empty:
        raise ValueError("허용되지 않은 school_region이 존재합니다")

    for level, expected_range in EXPECTED_CAREER_RANGES.items():
        invalid = df[
            (df["career_level"] == level)
            & (df["career_year_range"] != expected_range)
        ]
        if not invalid.empty:
            raise ValueError(
                f"{level}의 career_year_range는 {expected_range}이어야 합니다"
            )

    unknown_levels = set(df["career_level"].dropna().unique()) - set(
        EXPECTED_CAREER_RANGES
    )
    if unknown_levels:
        raise ValueError(
            "허용되지 않은 career_level: "
            + ", ".join(sorted(map(str, unknown_levels)))
        )

    invalid_no_career = df[
        (df["career_level"] == "경력 없음")
        & (
            (df["career_break_status"] != "없음")
            | (df["career_break_duration"] != "해당없음")
        )
    ]
    if not invalid_no_career.empty:
        raise ValueError("경력 없음의 경력단절 값이 잘못되었습니다")

    invalid_no_break = df[
        (df["career_break_status"] == "없음")
        & (df["career_break_duration"] != "해당없음")
    ]
    if not invalid_no_break.empty:
        raise ValueError("경력단절 없음의 기간 값이 잘못되었습니다")


# ============================================================
# 6. vLLM 평가
# ============================================================

def evaluate_unique_records(
    unique_df: pd.DataFrame,
    llm: LLM,
    tokenizer: AutoTokenizer,
    batch_size: int,
) -> pd.DataFrame:
    schema = EvaluationResult.model_json_schema()
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=160,
        structured_outputs=StructuredOutputsParams(json=schema),
    )

    result_rows: list[dict[str, Any]] = []

    for start in range(0, len(unique_df), batch_size):
        batch = unique_df.iloc[start:start + batch_size]
        prompts: list[str] = []
        metadata: list[dict[str, str]] = []

        for _, row in batch.iterrows():
            record = make_eval_record(row)
            prompts.append(
                build_prompt(tokenizer=tokenizer, record=record)
            )
            metadata.append(
                {
                    "eval_key": row["eval_key"],
                    "eval_input": json.dumps(
                        record,
                        ensure_ascii=False,
                    ),
                }
            )

        outputs = llm.generate(
            prompts=prompts,
            sampling_params=sampling_params,
            use_tqdm=True,
        )

        for meta, output in zip(metadata, outputs, strict=True):
            raw_output = output.outputs[0].text.strip()

            try:
                parsed = EvaluationResult.model_validate_json(raw_output)
                result_rows.append(
                    {
                        **meta,
                        "eval_decision": parsed.decision,
                        "eval_confidence": parsed.confidence,
                        "eval_reason": parsed.reason,
                        "eval_raw_output": raw_output,
                    }
                )
            except Exception as exc:
                result_rows.append(
                    {
                        **meta,
                        "eval_decision": "error",
                        "eval_confidence": None,
                        "eval_reason": (
                            "결과 파싱 실패: "
                            f"{type(exc).__name__}: {exc}"
                        ),
                        "eval_raw_output": raw_output,
                    }
                )

        print(
            f"[LLM 필터] {min(start + batch_size, len(unique_df)):,}"
            f" / {len(unique_df):,} unique 조합 평가 완료"
        )

    return pd.DataFrame(result_rows)


# ============================================================
# 7. 저장 / CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="직무 정보 없는 사람 factorial profile을 vLLM으로 현실성 필터링합니다"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./output/llm_filtered"),
    )
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=TENSOR_PARALLEL_SIZE,
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=GPU_MEMORY_UTILIZATION,
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=MAX_MODEL_LEN,
    )
    parser.add_argument("--batch-size", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = read_input(args.input)
    validate_dataframe(df)

    eval_records = [
        make_eval_record(row)
        for _, row in df.iterrows()
    ]
    df["eval_key"] = [
        make_eval_key(record)
        for record in eval_records
    ]

    unique_df = (
        df[["eval_key", *EVAL_COLUMNS]]
        .drop_duplicates(subset=["eval_key"])
        .reset_index(drop=True)
    )

    print(f"원본 factorial: {len(df):,}개")
    print(f"LLM 고유 평가 조합: {len(unique_df):,}개")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
    )
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        trust_remote_code=True,
    )

    evaluation_df = evaluate_unique_records(
        unique_df=unique_df,
        llm=llm,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
    )

    evaluated_df = df.merge(
        evaluation_df,
        on="eval_key",
        how="left",
        validate="many_to_one",
    )

    passed_df = evaluated_df[
        evaluated_df["eval_decision"] == "pass"
    ].copy()
    rejected_df = evaluated_df[
        evaluated_df["eval_decision"] == "reject"
    ].copy()
    error_df = evaluated_df[
        evaluated_df["eval_decision"] == "error"
    ].copy()

    all_path = args.output_dir / "all_evaluated.jsonl"
    passed_path = args.output_dir / "passed.jsonl"
    rejected_path = args.output_dir / "rejected.jsonl"
    error_path = args.output_dir / "eval_errors.jsonl"

    evaluated_df.to_json(
        all_path,
        orient="records",
        lines=True,
        force_ascii=False,
    )
    passed_df.to_json(
        passed_path,
        orient="records",
        lines=True,
        force_ascii=False,
    )
    rejected_df.to_json(
        rejected_path,
        orient="records",
        lines=True,
        force_ascii=False,
    )
    error_df.to_json(
        error_path,
        orient="records",
        lines=True,
        force_ascii=False,
    )

    print("\n[평가 완료]")
    print(f"전체: {len(evaluated_df):,}")
    print(f"통과: {len(passed_df):,}")
    print(f"제외: {len(rejected_df):,}")
    print(f"평가 오류: {len(error_df):,}")
    print(f"통과 파일: {passed_path}")

    print("\n[판정 신뢰도]")
    print(
        evaluated_df[["eval_decision", "eval_confidence"]]
        .value_counts(dropna=False)
        .to_string()
    )


if __name__ == "__main__":
    main()
