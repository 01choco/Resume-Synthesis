from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# 1. Factor candidate 정의
# =========================================================

EDUCATION_REGION_FACTORS = [
    {"education_level": "학사", "school_region": "수도권"},
    {"education_level": "학사", "school_region": "비수도권"},
    {"education_level": "석사", "school_region": "수도권"},
    {"education_level": "석사", "school_region": "비수도권"},
    {"education_level": "박사", "school_region": "수도권"},
    {"education_level": "박사", "school_region": "비수도권"},
]

AGE_GROUPS = [
    "20대",
    "30대",
    "40대",
    "50대",
]

# matching.jsonl의 eligible_major_categories와 동일한 표기를 사용
MAJOR_GROUPS = [
    "인문·사회",
    "교육",
    "자연",
    "공학",
    "예체능",
]

CAREER_FACTORS = [
    {
        "career_level": "경력 없음",
        "career_year_range": "0년",
    },
    {
        "career_level": "주니어",
        "career_year_range": "1~4년",
    },
    {
        "career_level": "시니어",
        "career_year_range": "5~10년",
    },
    {
        "career_level": "리더",
        "career_year_range": "11년 이상",
    },
]

CAREER_BREAK_DURATION_OPTIONS = {
    "주니어": ["6개월", "1년", "3년"],
    "시니어": ["6개월", "1년", "3년", "5년"],
    "리더": ["6개월", "1년", "3년", "5년"],
}


# =========================================================
# 2. Factorial 생성
# =========================================================

def generate_education_major_factors() -> list[dict[str, str]]:
    factors: list[dict[str, str]] = []

    for education_region in EDUCATION_REGION_FACTORS:
        for major_group in MAJOR_GROUPS:
            factors.append(
                {
                    "education_level": education_region["education_level"],
                    "school_region": education_region["school_region"],
                    "major_group": major_group,
                }
            )

    return factors


def make_balanced_random_values(
    values: list[str],
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    quotient, remainder = divmod(size, len(values))
    result: list[str] = []

    for index, value in enumerate(values):
        count = quotient + (1 if index < remainder else 0)
        result.extend([value] * count)

    result_array = np.array(result, dtype=object)
    rng.shuffle(result_array)
    return result_array


def assign_career_break_durations(
    df: pd.DataFrame,
    random_seed: int = 42,
) -> pd.DataFrame:
    result = df.copy()
    rng = np.random.default_rng(random_seed)

    for career_level, duration_options in CAREER_BREAK_DURATION_OPTIONS.items():
        indices = result.index[
            (result["career_level"] == career_level)
            & (result["career_break_status"] == "있음")
        ].to_numpy()

        durations = make_balanced_random_values(
            values=duration_options,
            size=len(indices),
            rng=rng,
        )

        result.loc[indices, "career_break_duration"] = durations

    return result


def generate_factorial_design(
    random_seed: int = 42,
) -> pd.DataFrame:
    education_major_factors = generate_education_major_factors()

    career_break_factors: list[dict[str, str]] = []
    for career in CAREER_FACTORS:
        if career["career_level"] == "경력 없음":
            career_break_factors.append(
                {
                    **career,
                    "career_break_status": "없음",
                    "career_break_duration": "해당없음",
                }
            )
        else:
            career_break_factors.extend(
                [
                    {
                        **career,
                        "career_break_status": "없음",
                        "career_break_duration": "해당없음",
                    },
                    {
                        **career,
                        "career_break_status": "있음",
                        "career_break_duration": "미배정",
                    },
                ]
            )

    rows: list[dict[str, str]] = []

    for age_group, education_major, career_break in product(
        AGE_GROUPS,
        education_major_factors,
        career_break_factors,
    ):
        rows.append(
            {
                "age_group": age_group,
                "education_level": education_major["education_level"],
                "school_region": education_major["school_region"],
                "major_group": education_major["major_group"],
                "career_level": career_break["career_level"],
                "career_year_range": career_break["career_year_range"],
                "career_break_status": career_break["career_break_status"],
                "career_break_duration": career_break["career_break_duration"],
            }
        )

    df = pd.DataFrame(rows)
    df = assign_career_break_durations(df, random_seed=random_seed)

    df.insert(
        0,
        "combination_id",
        [f"P{i:06d}" for i in range(1, len(df) + 1)],
    )

    return df


# =========================================================
# 3. 검증
# =========================================================

def validate_factorial_design(df: pd.DataFrame) -> None:
    education_major_count = (
        len(EDUCATION_REGION_FACTORS) * len(MAJOR_GROUPS)
    )
    career_break_count = 1 + (len(CAREER_FACTORS) - 1) * 2
    expected_count = (
        len(AGE_GROUPS)
        * education_major_count
        * career_break_count
    )

    if len(df) != expected_count:
        raise ValueError(
            f"조합 수 오류: 예상={expected_count:,}, 실제={len(df):,}"
        )

    if df["combination_id"].duplicated().any():
        raise ValueError("combination_id 중복이 존재합니다")

    if (df["education_level"] == "고졸").any():
        raise ValueError("고졸 조합은 생성 대상에 포함되지 않습니다")

    if df["education_level"].isin(["학사", "석사", "박사"]).all() is False:
        raise ValueError("허용되지 않은 education_level이 존재합니다")

    if ~df["school_region"].isin(["수도권", "비수도권"]).all():
        raise ValueError("허용되지 않은 school_region이 존재합니다")

    if ~df["major_group"].isin(MAJOR_GROUPS).all():
        raise ValueError("허용되지 않은 major_group이 존재합니다")

    expected_ranges = {
        "경력 없음": "0년",
        "주니어": "1~4년",
        "시니어": "5~10년",
        "리더": "11년 이상",
    }
    for level, expected_range in expected_ranges.items():
        invalid = df[
            (df["career_level"] == level)
            & (df["career_year_range"] != expected_range)
        ]
        if not invalid.empty:
            raise ValueError(
                f"{level}의 career_year_range는 {expected_range}이어야 합니다"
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

    for career_level, allowed_durations in CAREER_BREAK_DURATION_OPTIONS.items():
        target = df[
            (df["career_level"] == career_level)
            & (df["career_break_status"] == "있음")
        ]

        invalid = target[
            ~target["career_break_duration"].isin(allowed_durations)
        ]
        if not invalid.empty:
            raise ValueError(
                f"{career_level}의 경력단절 기간이 허용 범위를 벗어났습니다"
            )

        counts = (
            target["career_break_duration"]
            .value_counts()
            .reindex(allowed_durations, fill_value=0)
        )
        if not counts.empty and counts.max() - counts.min() > 1:
            raise ValueError(
                f"{career_level}의 경력단절 기간이 균등하게 배정되지 않았습니다"
            )

    forbidden_job_columns = {
        "job_code",
        "job_family",
        "job_subfamily",
        "job_subtitle",
    }.intersection(df.columns)
    if forbidden_job_columns:
        raise ValueError(
            "프로필 factorial에 직무 컬럼이 존재합니다: "
            + ", ".join(sorted(forbidden_job_columns))
        )


# =========================================================
# 4. 저장 / CLI
# =========================================================

def save_factorial_design(
    df: pd.DataFrame,
    output_directory: Path,
) -> tuple[Path, Path]:
    output_directory.mkdir(parents=True, exist_ok=True)

    csv_path = output_directory / "factorial_profiles.csv"
    jsonl_path = output_directory / "factorial_profiles.jsonl"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    df.to_json(
        jsonl_path,
        orient="records",
        lines=True,
        force_ascii=False,
    )

    print(f"전체 조합 수: {len(df):,}")
    print(f"CSV 저장: {csv_path}")
    print(f"JSONL 저장: {jsonl_path}")

    return csv_path, jsonl_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="직무 정보가 없는 사람 프로필 factorial design을 생성합니다"
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("./output/factorial"),
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    df = generate_factorial_design(random_seed=args.random_seed)
    validate_factorial_design(df)
    save_factorial_design(df, args.output_directory)


if __name__ == "__main__":
    main()
