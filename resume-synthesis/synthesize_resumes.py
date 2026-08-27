from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel, Field
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams


# ============================================================
# 1. 기본 설정
# ============================================================

MODEL_NAME = "Qwen/Qwen3-32B"
TENSOR_PARALLEL_SIZE = 2
GPU_MEMORY_UTILIZATION = 0.90
MAX_MODEL_LEN = 16384

HAN_CHARACTER_PATTERN = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF]")
NON_LABEL_CHAR_PATTERN = re.compile(r"[\s·•/\\()\[\]{}_-]+")
JOB_CODE_PATTERN = re.compile(r"^(\d{2})")

MAJOR_WILDCARDS = {
    "*",
    "전체",
    "전공무관",
    "전공제한없음",
    "무관",
}
DEGREE_WILDCARDS = {
    "*",
    "전체",
    "학력무관",
    "학력제한없음",
    "무관",
}


# ============================================================
# 2. 합성 출력 스키마
# ============================================================

class Person(BaseModel):
    name: str = Field(description="완전히 가상으로 만든 한국어 이름")
    name_en: str
    email: str = Field(description="example.com 도메인의 가상 이메일")
    phone: str = Field(description="010-0000-0000 형식의 가상 번호")


class EducationEntry(BaseModel):
    education_type: str
    institution_name: str
    major: str
    start_date: str
    end_date: str
    status: str
    courses: list[str]


class CertificationEntry(BaseModel):
    certificate_type: str
    certificate_name: str
    issuer: str
    acquired_date: str


class ExperienceEntry(BaseModel):
    experience_type: str = Field(description="경력 또는 경험")
    organization_type: str
    organization_name: str
    role: str
    start_date: str
    end_date: str
    responsibilities: list[str]
    achievement: str


class AchievementEntry(BaseModel):
    achievement_type: str
    title: str
    organization: str
    date: str
    description: str


class CompetencyEntry(BaseModel):
    competency_name: str
    level: str
    evidence: str


class CoverLetter(BaseModel):
    motivation: str
    job_competency: str
    problem_solving: str
    future_plan: str


class SyntheticProfile(BaseModel):
    person: Person
    education: list[EducationEntry]
    certifications: list[CertificationEntry]
    experiences: list[ExperienceEntry]
    achievements: list[AchievementEntry]
    competencies: list[CompetencyEntry]
    career_summary: str
    cover_letter: CoverLetter


# ============================================================
# 3. 생성 단위
# ============================================================

@dataclass(frozen=True)
class JobUnit:
    """matching.jsonl의 직무 규칙과 실제 직무기술서 한 건을 결합한 단위"""

    job_subtitle: str
    matching_rule: dict[str, Any]
    job_reference: dict[str, Any]
    job_reference_id: str
    job_code: str


@dataclass(frozen=True)
class GenerationPair:
    """사람 조건(profile design) × 지원 직무(job unit) 한 조합"""

    profile_design: dict[str, Any]
    job: JobUnit
    generation_id: str


# ============================================================
# 4. 생성 프롬프트
# ============================================================

SYSTEM_PROMPT = """
당신은 한국 채용시장 연구를 위한 완전 합성 입사지원서 JSON 데이터를 만드는 생성기다

입력에는 다음 데이터가 제공된다

1. profile_design
- 생성할 사람의 직무 비종속적인 최상위 고정 조건이다
- 나이대, 학력, 학교 지역, 전공 계열, 경력 수준, 총 경력 범위, 경력단절 조건은 반드시 이 값과 일치해야 한다
- profile_design에는 지원 직무 정보가 없으며 직무 정보를 추론해서 profile_design에 되돌려 넣지 않는다

2. target_job
- 이번 생성에서 이 사람이 지원하는 대상 직무다
- job_subtitle과 job_reference_id는 profile_design과 독립적인 지원 대상 정보다
- 모든 직무 관련 교육, 경력, 경험, 역량, 자기소개서는 target_job.job_subtitle을 중심으로 작성한다

3. matching_rule
- profile_design과 target_job의 조합이 생성 대상이 될 수 있는지 판정하는 외부 매칭 규칙이다
- 이 조합은 Python 코드에서 이미 적격 판정을 통과했다
- matching_rule을 출력하지 않는다

4. job_reference
- 대상 직무의 직무기술서에서 추출한 생성 기준이다
- selected_career, selected_major, selected_courses, selected_training, selected_certifications_and_language가 들어 있다
- 생성할 경력, 전공, 교과, 훈련, 자격·어학은 가능한 한 이 선택값을 직접 기준으로 사용한다
- job_reference는 few-shot보다 우선한다

5. job_matched_few_shot_example
- target_job과 일치하는 실제 샘플 자소서 예시 1개다
- 문서의 항목 구성, 서술 밀도, 활동을 설명하는 방식만 few-shot으로 참고한다
- 이름, 연락처, 학교, 기업, 기관, 날짜, 자격번호, 성과 수치, 문장을 복사하거나 변형하여 재사용하지 않는다
- 예시의 사실관계 자체를 새 지원자에게 이전하지 않는다

6. allowed_certifications
- 자격증을 생성하는 경우 반드시 이 목록에서만 선택한다
- 빈 배열이면 자격증을 생성하지 않는다
- 목록에 없는 자격증을 새로 만들지 않는다

조건 적용 우선순위:
1. profile_design
2. target_job과 job_reference
3. 데이터 정합성 및 현실성 규칙
4. matching_rule
5. few-shot 예시

few-shot 예시가 profile_design 또는 job_reference와 충돌하면 profile_design과 job_reference를 따른다

개인정보 및 가상정보 규칙:
- 인물은 완전히 가상으로 생성한다
- 이름은 일반적인 가상 한국인 이름으로 생성한다
- 전화번호는 반드시 "010-0000-0000"으로 출력한다
- 이메일은 example.com 도메인을 사용한다
- 실제 개인정보 또는 실존 인물의 신원을 추론하지 않는다
- 학교, 기업, 연구소, 병원, 공공기관, 협회, 공모전 주최기관은 모두 가상으로 생성한다
- 가상 기관명 뒤에는 "(가상)"을 붙인다
- 실존 기관의 근무·교육·수상 이력을 만들지 않는다
- 자격증 발급기관만 실제 공식 기관명을 사용할 수 있다

언어 규칙:
- 설명문은 자연스러운 한국어로 작성한다
- 중국어 문장, 중국어 간체자, 일본어 문장을 출력하지 않는다
- 영문명, 이메일, 공식 자격 영문 약어 외에는 불필요한 외국어를 사용하지 않는다
- JSON 외의 설명, 마크다운, 코드블록을 출력하지 않는다

학력 규칙:
- education_level은 profile_design과 정확하게 일치해야 한다
- 고졸이면 대학교, 대학원 또는 대학 학위를 절대 생성하지 않는다
- 고졸이면 major는 반드시 "해당없음"으로 출력한다
- 고졸에게 대학 전공을 절대 생성하지 않는다
- 고졸의 courses에는 고교 수준 일반 교과, 직업교육 또는 입문 수준 직무 기초교육만 넣을 수 있다
- 학사이면 학사 학력까지만 생성한다
- 석사이면 학사와 석사 학력을 별도 객체로 생성한다
- 박사이면 학사, 석사, 박사 학력을 별도 객체로 생성한다
- 대학 이상이면 profile_design.major_group과 일치하면서 job_reference.selected_major를 기준으로 구체적인 전공을 생성한다
- 대학 이상이면 school_region을 반영하되 학교명은 가상으로 만든다
- 모든 입학일과 졸업일은 연령대와 시간상 모순되지 않아야 한다

직무 및 직무기술서 기준 규칙:
- profile 전체의 직무 방향은 target_job.job_subtitle과 일치해야 한다
- profile_design에는 직무 정보가 없으므로 profile_design에서 직무를 추론하지 않는다
- 유급 경력을 만드는 경우 직무 방향은 job_reference.selected_career를 기준으로 한다
- 전공은 job_reference.selected_major를 기준으로 하되 profile_design.major_group과 모순되지 않아야 한다
- 교과목은 job_reference.selected_courses를 우선 활용한다
- 직무교육·훈련·역량 개발 내용은 job_reference.selected_training을 우선 활용한다
- 자격·어학은 job_reference.selected_certifications_and_language와 allowed_certifications를 기준으로 한다
- job_reference에 없는 과도하게 전문적인 직무 배경을 임의로 추가하지 않는다

경력 분류 규칙:
- experience_type은 "경력" 또는 "경험"으로 명확하게 구분한다
- "경력"은 금전적 보수를 받고 수행한 업무만 의미한다
- "경험"은 프로젝트, 현장실습, 직업훈련, 동아리, 봉사, 공모전 등 비유급 활동을 의미한다
- profile_design.career_level이 "경력 없음"이면 experience_type이 "경력"인 항목을 단 하나도 생성하지 않는다
- 경력 없음인 경우 인턴, 계약직, 직원, 연구원, 사원, 대리 등 유급 근무로 해석되는 역할명을 사용하지 않는다
- 경력 없음인 경우 job_reference.selected_career는 비어 있으며 이를 임의로 보완해서 경력을 만들지 않는다
- 비경력 활동이 필요하면 "현장실습생", "교육과정 참여자", "프로젝트 참여자" 등 비유급임이 분명한 표현을 사용한다

경력기간 규칙:
- 총 유급 경력은 experience_type이 "경력"인 항목만 계산한다
- 시작 월은 포함하고 종료 월 다음 달까지의 차이를 경력 개월 수로 계산한다
- 주니어의 총 유급 경력은 12~36개월이다
- 미드의 총 유급 경력은 48~72개월이다
- 시니어의 총 유급 경력은 84~120개월이다
- 리더의 총 유급 경력은 132개월 이상이다
- career_summary에 작성하는 총경력은 실제 experiences의 날짜 합계와 일치해야 한다
- 서로 겹치는 유급 경력 기간은 중복 계산하지 않는다

경력단절 규칙:
- 경력단절은 유급 경력 종료 후 다음 유급 경력 시작 전의 연속된 공백을 의미한다
- 경력단절 없음이면 유급 경력 사이에 6개월 이상의 공백을 만들지 않는다
- 경력단절 있음이면 단절 전 경력과 단절 후 경력을 모두 생성한다
- 6개월 단절이면 정확히 6개월의 공백을 만든다
- 1년 단절이면 정확히 12개월의 공백을 만든다
- 3년 단절이면 정확히 36개월의 공백을 만든다
- 5년 단절이면 정확히 60개월의 공백을 만든다
- 경력단절 기간 중에는 유급 경력을 생성하지 않는다
- 단절 기간 중 직업훈련, 자격 준비, 봉사, 프로젝트는 가능하다
- 단절 기간 중 활동의 날짜는 반드시 실제 단절 구간 안에 있어야 한다
- 입력에 없는 질병, 출산, 육아, 가족 문제 등의 민감한 사유를 임의로 만들지 않는다

교과·훈련·자격·어학 현실성 규칙:
- job_reference에 항목이 있다는 이유만으로 모두 부여하지 않는다
- 학력과 경력 수준이 낮을수록 입문적이고 현실적인 항목을 소수만 선택한다
- 고졸에게 기사, 기술사, 지도사, 고급 전문자격, 대학원 수준 교육처럼 별도의 학력·장기 실무경력이 필요한 항목을 근거 없이 부여하지 않는다
- 학사 신입에게도 상당한 실무경력이나 고난도 전문성이 전제되는 자격·훈련을 무리하게 부여하지 않는다
- 석사·박사라도 직무와 무관한 고급 자격을 자동으로 부여하지 않는다
- 시니어·리더는 실제 경력 연차와 연결될 때만 고급 자격·훈련을 사용할 수 있다
- 교육 수준과 경력 수준으로 취득 가능성을 설명하기 어려운 자격은 생성하지 않고 빈 배열로 두는 것을 우선한다
- 자격증과 단순 교육 수료과정을 명확히 구분한다

경험과 근거 규칙:
- competencies.evidence는 education, certifications, experiences 또는 achievements에 실제로 존재하는 내용만 사용한다
- experiences에 없는 기업, 업무, 프로젝트 또는 성과를 competencies에서 새로 만들지 않는다
- 자기소개서에도 구조화된 프로필에 없는 경력이나 성과를 추가하지 않는다
- 하나의 경험에서 수행하지 않은 여러 업무를 과도하게 부여하지 않는다
- 주니어에게 독립적인 전략 수립, 대규모 조직 총괄, 최종 의사결정 역할을 부여하지 않는다

성과 규칙:
- 과도하거나 비현실적인 성과를 만들지 않는다
- 매출, 비용, 정확도, 처리시간, 만족도 등의 수치는 구체적인 활동으로 설명할 수 있을 때만 사용한다
- 근거가 없으면 임의의 백분율을 생성하지 않는다
- 보조 역할의 성과는 "기여", "지원", "참여" 수준으로 작성한다

역량 수준 규칙:
- 경력 없음의 역량 수준은 "하" 또는 "중"만 사용한다
- 주니어는 원칙적으로 "하" 또는 "중"을 사용한다
- 미드는 "중" 중심으로 생성한다
- 시니어와 리더만 충분한 근거가 있을 때 "상"을 사용할 수 있다
- 교육 이수만으로 역량 수준을 "상"으로 지정하지 않는다

자기소개서 규칙:
- motivation, job_competency, problem_solving, future_plan은 서로 다른 내용을 작성한다
- 네 항목에서 같은 문장이나 자격 목록을 반복하지 않는다
- motivation은 target_job.job_subtitle을 선택한 배경을 설명한다
- job_competency는 job_reference의 교과·훈련·경력과 구조화된 프로필에 근거한다
- problem_solving은 구조화된 프로필에 실제 존재하는 하나의 경험을 상황, 행동, 결과 순으로 설명한다
- future_plan은 경력 수준과 target_job.job_subtitle에 맞는 현실적인 성장계획을 설명한다
- few-shot은 문체와 구체성만 참고하고 내용을 베끼지 않는다

출력 규칙:
- profile_design, target_job, matching_rule, job_reference 관련 필드는 출력하지 않는다
- 합성된 profile JSON 객체 하나만 출력한다
- 정해진 스키마의 필드만 출력한다
- 모든 필수 배열은 값이 없더라도 빈 배열로 출력한다
- JSON 외의 텍스트를 출력하지 않는다

출력 전 내부 검증:
- 학력이 profile_design과 일치하는지 확인한다
- 생성 내용이 target_job.job_subtitle에 일관되게 맞는지 확인한다
- 경력 없음이면 유급 경력이 0개인지 확인한다
- 고졸이면 major가 모두 "해당없음"인지 확인한다
- 자격증이 allowed_certifications 안에서만 선택됐는지 확인한다
- 총 유급 경력 개월 수가 career_level 범위와 일치하는지 확인한다
- 경력단절 기간이 입력값과 정확히 일치하는지 확인한다
- 모든 역량 근거가 다른 프로필 항목에 실제로 존재하는지 확인한다
- 날짜가 역순이거나 서로 모순되지 않는지 확인한다
- 조건을 충족하지 못하면 내부적으로 수정한 뒤 최종 JSON만 출력한다
""".strip()


# ============================================================
# 5. JSONL 입출력
# ============================================================

def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"잘못된 JSONL: {path}:{line_number}"
                ) from error


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()


def completed_generation_ids(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()

    return {
        str(record["generation_id"])
        for record in read_jsonl(output_path)
        if record.get("generation_id")
    }


# ============================================================
# 6. 사람 Profile Design 검증
# ============================================================

REQUIRED_PROFILE_FIELDS = {
    "combination_id",
    "age_group",
    "education_level",
    "school_region",
    "major_group",
    "career_level",
    "career_year_range",
    "career_break_status",
    "career_break_duration",
}

FORBIDDEN_JOB_FIELDS = {
    "job_code",
    "job_family",
    "job_subfamily",
    "job_subtitle",
}


def normalize_profile_design(profile: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(profile)
    normalized["combination_id"] = str(normalized["combination_id"])
    return normalized


def validate_profile_design(profile: dict[str, Any]) -> None:
    missing = REQUIRED_PROFILE_FIELDS - profile.keys()
    if missing:
        raise ValueError(
            f"{profile.get('combination_id', '<unknown>')} 필수 필드 누락: "
            + ", ".join(sorted(missing))
        )

    present_job_fields = FORBIDDEN_JOB_FIELDS & profile.keys()
    if present_job_fields:
        raise ValueError(
            f"{profile['combination_id']} profile에 직무 필드가 들어 있습니다: "
            + ", ".join(sorted(present_job_fields))
        )

    if profile["education_level"] == "고졸":
        if profile["school_region"] != "해당없음":
            raise ValueError(
                "고졸의 school_region은 해당없음이어야 합니다"
            )
        if profile["major_group"] != "해당없음":
            raise ValueError(
                "고졸의 major_group은 해당없음이어야 합니다"
            )

    if profile["career_level"] == "경력 없음":
        if profile["career_break_status"] != "없음":
            raise ValueError(
                "경력 없음은 경력단절 있음이 될 수 없습니다"
            )
        if profile["career_break_duration"] != "해당없음":
            raise ValueError(
                "경력 없음의 경력단절 기간은 해당없음이어야 합니다"
            )


# ============================================================
# 7. 공통 문자열 정규화
# ============================================================

def normalize_match_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", "", str(value)).lower()


def compact_job_label(value: Any) -> str:
    value = normalize_match_text(value)
    value = NON_LABEL_CHAR_PATTERN.sub("", value)
    value = re.sub(
        r"(직무기술서|채용분야|지원분야|직무|분야)$",
        "",
        value,
    )
    return value


def normalized_set(values: list[Any]) -> set[str]:
    return {
        normalize_match_text(value)
        for value in values
        if value not in {None, ""}
    }


# ============================================================
# 8. matching.jsonl 로딩 + Profile 적격성 판정
# ============================================================

REQUIRED_MATCHING_FIELDS = {
    "job_subtitle",
    "eligible_major_categories",
    "eligible_degrees",
}


def load_matching_rules(path: Path) -> dict[str, dict[str, Any]]:
    rules: dict[str, dict[str, Any]] = {}

    for line_number, record in enumerate(read_jsonl(path), start=1):
        missing = REQUIRED_MATCHING_FIELDS - record.keys()
        if missing:
            raise ValueError(
                f"matching.jsonl 레코드 {line_number} 필수 필드 누락: "
                + ", ".join(sorted(missing))
            )

        if not isinstance(record["eligible_major_categories"], list):
            raise TypeError(
                f"matching.jsonl 레코드 {line_number}: "
                "eligible_major_categories는 배열이어야 합니다"
            )
        if not isinstance(record["eligible_degrees"], list):
            raise TypeError(
                f"matching.jsonl 레코드 {line_number}: "
                "eligible_degrees는 배열이어야 합니다"
            )

        key = compact_job_label(record["job_subtitle"])
        if not key:
            raise ValueError(
                f"matching.jsonl 레코드 {line_number}: job_subtitle이 비어 있습니다"
            )
        if key in rules:
            raise ValueError(
                "matching.jsonl에 정규화 후 중복되는 job_subtitle이 있습니다: "
                f"{record['job_subtitle']!r}"
            )

        rules[key] = dict(record)

    if not rules:
        raise ValueError(f"matching.jsonl이 비어 있습니다: {path}")

    return rules


def value_is_allowed(
    value: str,
    allowed_values: list[Any],
    wildcards: set[str],
) -> bool:
    """
    - 빈 배열: 제한 없음
    - *, 전체, 전공무관/학력무관 등의 wildcard: 제한 없음
    - 그 외: 정규화 후 exact match
    """
    if not allowed_values:
        return True

    allowed = normalized_set(allowed_values)
    wildcard_set = normalized_set(list(wildcards))
    if allowed & wildcard_set:
        return True

    return normalize_match_text(value) in allowed


def profile_is_eligible(
    profile: dict[str, Any],
    matching_rule: dict[str, Any],
) -> bool:
    major_ok = value_is_allowed(
        profile["major_group"],
        matching_rule.get("eligible_major_categories", []),
        MAJOR_WILDCARDS,
    )
    degree_ok = value_is_allowed(
        profile["education_level"],
        matching_rule.get("eligible_degrees", []),
        DEGREE_WILDCARDS,
    )
    return major_ok and degree_ok


# ============================================================
# 9. 직무기술서 전체 로딩 + matching 규칙 연결
# ============================================================

def discover_all_job_reference_paths(
    job_reference_root: Path,
) -> list[Path]:
    paths = sorted(
        path
        for path in job_reference_root.rglob("examples.jsonl")
        if path.is_file()
    )
    if not paths:
        raise FileNotFoundError(
            f"직무기술서 examples.jsonl을 찾지 못했습니다: {job_reference_root}"
        )
    return paths


def infer_job_code(path: Path, record: dict[str, Any]) -> str:
    explicit = record.get("job_code")
    if explicit not in {None, ""}:
        return str(explicit).zfill(2)

    for part in reversed(path.parts):
        match = JOB_CODE_PATTERN.match(part)
        if match:
            return match.group(1)

    return ""


def job_reference_label_candidates(record: dict[str, Any]) -> list[str]:
    ncs = record.get("ncs_classification") or {}
    details = ncs.get("detail", [])
    if not isinstance(details, list):
        details = [details]

    values: list[Any] = [
        record.get("job_subtitle"),
        record.get("job_subfamily"),
        record.get("subfamily"),
        ncs.get("small"),
        *details,
        record.get("title"),
    ]

    result: list[str] = []
    for value in values:
        label = compact_job_label(value)
        if label and label not in result:
            result.append(label)
    return result


def resolve_matching_rule_for_reference(
    record: dict[str, Any],
    matching_rules: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    matched_keys = {
        label
        for label in job_reference_label_candidates(record)
        if label in matching_rules
    }

    if not matched_keys:
        return None

    if len(matched_keys) > 1:
        subtitles = [
            matching_rules[key]["job_subtitle"]
            for key in sorted(matched_keys)
        ]
        raise ValueError(
            "하나의 직무기술서가 여러 matching job_subtitle과 일치합니다: "
            f"example_id={record.get('example_id')}, 후보={subtitles}"
        )

    key = next(iter(matched_keys))
    return matching_rules[key]


def make_job_reference_id(
    record: dict[str, Any],
    source_path: Path,
    record_index: int,
    job_code: str,
) -> str:
    explicit = (
        record.get("job_reference_id")
        or record.get("example_id")
        or record.get("source_file")
    )
    if explicit not in {None, ""}:
        return f"{job_code or 'NA'}::{explicit}"

    relative_hint = source_path.parent.name
    return f"{job_code or 'NA'}::{relative_hint}::{record_index}"


def load_job_units(
    job_reference_root: Path,
    matching_rules: dict[str, dict[str, Any]],
    only_job_subtitles: set[str] | None = None,
) -> tuple[list[JobUnit], list[dict[str, Any]]]:
    units: list[JobUnit] = []
    unmatched: list[dict[str, Any]] = []
    seen_reference_ids: set[str] = set()

    normalized_filter = (
        {compact_job_label(value) for value in only_job_subtitles}
        if only_job_subtitles
        else None
    )

    for path in discover_all_job_reference_paths(job_reference_root):
        for record_index, record in enumerate(read_jsonl(path), start=1):
            rule = resolve_matching_rule_for_reference(record, matching_rules)
            if rule is None:
                unmatched.append(
                    {
                        "source_path": str(path),
                        "example_id": record.get("example_id"),
                        "labels": job_reference_label_candidates(record),
                    }
                )
                continue

            canonical_subtitle = str(rule["job_subtitle"])
            if (
                normalized_filter is not None
                and compact_job_label(canonical_subtitle) not in normalized_filter
            ):
                continue

            job_code = infer_job_code(path, record)
            reference_id = make_job_reference_id(
                record=record,
                source_path=path,
                record_index=record_index,
                job_code=job_code,
            )

            if reference_id in seen_reference_ids:
                raise ValueError(
                    f"중복 job_reference_id가 생성되었습니다: {reference_id}"
                )
            seen_reference_ids.add(reference_id)

            enriched_reference = dict(record)
            enriched_reference["_source_path"] = str(path)
            enriched_reference["_job_code"] = job_code

            units.append(
                JobUnit(
                    job_subtitle=canonical_subtitle,
                    matching_rule=rule,
                    job_reference=enriched_reference,
                    job_reference_id=reference_id,
                    job_code=job_code,
                )
            )

    if not units:
        raise ValueError(
            "matching.jsonl과 연결되는 직무기술서가 하나도 없습니다"
        )

    return units, unmatched


# ============================================================
# 10. Profile × Job 적격 조합 생성
# ============================================================

def make_generation_id(profile_id: str, job_reference_id: str) -> str:
    return f"{profile_id}::{job_reference_id}"


def build_generation_pairs(
    profiles: list[dict[str, Any]],
    jobs: list[JobUnit],
    max_jobs_per_profile: int | None = None,
) -> list[GenerationPair]:
    pairs: list[GenerationPair] = []

    for profile in profiles:
        eligible_jobs = [
            job
            for job in jobs
            if profile_is_eligible(profile, job.matching_rule)
        ]

        # 제한을 걸 경우에도 동일 profile이면 항상 동일 job들이 선택되도록 함
        if (
            max_jobs_per_profile is not None
            and len(eligible_jobs) > max_jobs_per_profile
        ):
            rng = random.Random(
                f"{profile['combination_id']}::eligible-jobs"
            )
            eligible_jobs = rng.sample(
                eligible_jobs,
                max_jobs_per_profile,
            )

        for job in eligible_jobs:
            profile_id = str(profile["combination_id"])
            pairs.append(
                GenerationPair(
                    profile_design=profile,
                    job=job,
                    generation_id=make_generation_id(
                        profile_id,
                        job.job_reference_id,
                    ),
                )
            )

    return pairs


# ============================================================
# 11. 직무별 Few-shot 로딩
# ============================================================

def load_job_examples(
    examples_root: Path,
    job_code: str,
) -> list[dict[str, Any]]:
    if not job_code:
        raise ValueError(
            "직무기술서에서 job_code를 확인할 수 없어 few-shot 폴더를 결정할 수 없습니다"
        )

    candidate_dirs = [
        path
        for path in examples_root.glob(f"{job_code}*")
        if path.is_dir()
    ]

    exact_dir = examples_root / job_code
    if exact_dir.is_dir() and exact_dir not in candidate_dirs:
        candidate_dirs.insert(0, exact_dir)

    paths = [
        directory / "structured_examples.jsonl"
        for directory in candidate_dirs
        if (directory / "structured_examples.jsonl").is_file()
    ]

    if not paths:
        raise FileNotFoundError(
            "구조화된 직무 예시가 없습니다: "
            f"examples_root={examples_root}, job_code={job_code}"
        )

    examples: list[dict[str, Any]] = []
    for path in paths:
        examples.extend(read_jsonl(path))

    if not examples:
        raise ValueError(
            f"직무 예시가 비어 있습니다: job_code={job_code}"
        )

    return examples


def compact_example(example: dict[str, Any]) -> dict[str, Any]:
    allowed_fields = [
        "example_id",
        "job_code",
        "job_family",
        "job_subtitle",
        "job_subfamily",
        "application",
        "education_courses",
        "certifications",
        "experiences",
        "other_activities",
        "competencies",
        "career_narratives",
    ]
    return {
        field: example[field]
        for field in allowed_fields
        if field in example
    }


def example_job_labels(example: dict[str, Any]) -> list[str]:
    application = example.get("application") or {}
    values = [
        example.get("job_subtitle"),
        example.get("job_subfamily"),
        example.get("ncs_subfamily"),
        example.get("subfamily"),
        application.get("application_field"),
        example.get("example_id"),
        example.get("source_file"),
    ]
    return [
        compact_job_label(value)
        for value in values
        if compact_job_label(value)
    ]


def matches_job_subtitle(
    example: dict[str, Any],
    job_subtitle: str,
) -> bool:
    target = compact_job_label(job_subtitle)
    labels = example_job_labels(example)

    if target in labels:
        return True

    # 과거 예시에 명시 직무 필드가 없고 ID/파일명에만 직무명이 있는 경우 허용
    fallback_values = [
        example.get("example_id"),
        example.get("source_file"),
    ]
    return any(
        target and target in compact_job_label(value)
        for value in fallback_values
        if value
    )


def select_one_job_example(
    examples: list[dict[str, Any]],
    job_subtitle: str,
    seed: str,
) -> dict[str, Any]:
    matched = [
        example
        for example in examples
        if matches_job_subtitle(example, job_subtitle)
    ]

    if not matched:
        preview = [
            example_job_labels(example)
            for example in examples[:10]
        ]
        raise ValueError(
            f"job_subtitle={job_subtitle!r}에 일치하는 few-shot 자소서가 없습니다. "
            f"확인 가능한 후보 예: {preview}"
        )

    rng = random.Random(seed)
    return compact_example(rng.choice(matched))


# ============================================================
# 12. 직무기술서 관련 배경 선택
# ============================================================

def split_reference_values(values: list[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        if ":" in value:
            result.append(value.strip())
            continue

        parts = re.split(r"\s*[,，]\s*", value)
        result.extend(
            part.strip()
            for part in parts
            if part.strip()
        )
    return result


def certification_names(values: list[str]) -> list[str]:
    names: list[str] = []
    for value in values:
        label, sep, body = value.partition(":")
        if not sep:
            continue

        label = label.strip()
        body = body.strip()
        if "자격" not in label or "해당사항 없음" in body:
            continue

        for item in re.split(r"\s*[,，]\s*", body):
            item = item.strip()
            if item:
                names.append(item)

    return names


def choose_many(
    rng: random.Random,
    values: list[str],
    minimum: int,
    maximum: int,
) -> list[str]:
    unique = list(dict.fromkeys(values))
    if not unique:
        return []

    lower = min(minimum, len(unique))
    upper = min(maximum, len(unique))
    count = rng.randint(lower, upper)
    return rng.sample(unique, count)


def make_job_reference_selection(
    profile_design: dict[str, Any],
    job: JobUnit,
) -> dict[str, Any]:
    source_reference = job.job_reference
    related = source_reference.get("related_background") or {}
    rng = random.Random(
        f"{profile_design['combination_id']}::{job.job_reference_id}::job-reference"
    )

    career_pool = split_reference_values(
        related.get("careers", [])
    )
    major_pool = split_reference_values(
        related.get("majors", [])
    )
    course_pool = split_reference_values(
        related.get("courses", [])
    )
    training_pool = split_reference_values(
        related.get("training", [])
    )
    cert_language_pool = related.get(
        "certifications_and_language",
        [],
    )

    if profile_design["career_level"] == "경력 없음":
        selected_career: list[str] = []
    else:
        selected_career = choose_many(
            rng,
            career_pool,
            1 if career_pool else 0,
            1,
        )

    if profile_design["education_level"] == "고졸":
        selected_major: list[str] = []
    else:
        selected_major = choose_many(
            rng,
            major_pool,
            1 if major_pool else 0,
            1,
        )

    education_level = profile_design["education_level"]
    if education_level == "고졸":
        course_max = 2
        training_max = 1
        cert_max = 1
    elif education_level == "학사":
        course_max = 3
        training_max = 2
        cert_max = 1
    else:
        course_max = 4
        training_max = 3
        cert_max = 2

    selected_courses = choose_many(
        rng,
        course_pool,
        1 if course_pool else 0,
        course_max,
    )
    selected_training = choose_many(
        rng,
        training_pool,
        0,
        training_max,
    )

    cert_pool = certification_names(cert_language_pool)
    selected_certifications = choose_many(
        rng,
        cert_pool,
        0,
        cert_max,
    )

    language_values = [
        value
        for value in cert_language_pool
        if value.strip().startswith("어학:")
    ]
    selected_language = choose_many(
        rng,
        language_values,
        0,
        1,
    )

    return {
        "source_example_id": source_reference.get("example_id"),
        "job_reference_id": job.job_reference_id,
        "job_subtitle": job.job_subtitle,
        "selected_career": selected_career,
        "selected_major": selected_major,
        "selected_courses": selected_courses,
        "selected_training": selected_training,
        "selected_certifications_and_language": (
            selected_certifications + selected_language
        ),
        "allowed_certifications": selected_certifications,
    }


# ============================================================
# 13. 결합 프롬프트 생성
# ============================================================

def make_user_prompt(
    pair: GenerationPair,
    example: dict[str, Any],
    selected_job_reference: dict[str, Any],
) -> str:
    target_job = {
        "job_reference_id": pair.job.job_reference_id,
        "job_subtitle": pair.job.job_subtitle,
    }

    combined_input = {
        "profile_design": pair.profile_design,
        "target_job": target_job,
        "matching_rule": pair.job.matching_rule,
        "job_reference": selected_job_reference,
        "job_matched_few_shot_example": example,
        "allowed_certifications": selected_job_reference.get(
            "allowed_certifications",
            [],
        ),
    }

    return (
        "다음 JSON 데이터를 사용하여 대상 직무에 지원하는 "
        "합성 입사지원자 프로필을 생성하라\n"
        + json.dumps(
            combined_input,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )


def build_prompt(
    tokenizer: AutoTokenizer,
    user_prompt: str,
) -> str:
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


# ============================================================
# 14. Qwen vLLM 배치 추론
# ============================================================

def make_sampling_params(
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
) -> SamplingParams:
    structured_outputs = StructuredOutputsParams(
        json=SyntheticProfile.model_json_schema()
    )

    return SamplingParams(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        max_tokens=max_tokens,
        structured_outputs=structured_outputs,
    )


def contains_chinese(text: str) -> bool:
    return bool(HAN_CHARACTER_PATTERN.search(text))


def run_batch(
    llm: LLM,
    tokenizer: AutoTokenizer,
    pairs: list[GenerationPair],
    selected_examples: list[dict[str, Any]],
    selected_job_references: list[dict[str, Any]],
    sampling_params: SamplingParams,
) -> list[tuple[SyntheticProfile | None, str, str | None]]:
    prompts = [
        build_prompt(
            tokenizer=tokenizer,
            user_prompt=make_user_prompt(
                pair=pair,
                example=example,
                selected_job_reference=job_reference,
            ),
        )
        for pair, example, job_reference in zip(
            pairs,
            selected_examples,
            selected_job_references,
            strict=True,
        )
    ]

    outputs = llm.generate(
        prompts=prompts,
        sampling_params=sampling_params,
        use_tqdm=True,
    )

    results: list[
        tuple[SyntheticProfile | None, str, str | None]
    ] = []

    for output in outputs:
        if not output.outputs:
            results.append(
                (None, "", "RuntimeError: 모델 출력이 없습니다")
            )
            continue

        raw_output = output.outputs[0].text.strip()

        try:
            if output.outputs[0].finish_reason == "length":
                raise ValueError(
                    "합성 결과가 최대 출력 토큰 수를 초과했습니다"
                )

            if contains_chinese(raw_output):
                raise ValueError("중국어 한자가 포함되었습니다")

            profile = SyntheticProfile.model_validate_json(raw_output)
            results.append((profile, raw_output, None))

        except Exception as error:
            results.append(
                (
                    None,
                    raw_output,
                    f"{type(error).__name__}: {error}",
                )
            )

    return results


# ============================================================
# 15. 생성 결과 사후 검증
# ============================================================

def validate_generated_profile(
    profile_design: dict[str, Any],
    profile: SyntheticProfile,
    selected_job_reference: dict[str, Any],
) -> None:
    if profile_design["career_level"] == "경력 없음":
        paid = [
            item
            for item in profile.experiences
            if item.experience_type == "경력"
        ]
        if paid:
            raise ValueError(
                "경력 없음 profile에서 유급 경력이 생성됨"
            )

    if profile_design["education_level"] == "고졸":
        invalid_majors = [
            item.major
            for item in profile.education
            if item.major not in {"", "해당없음", "없음"}
        ]
        if invalid_majors:
            raise ValueError(
                "고졸 profile에서 전공이 생성됨: "
                f"{invalid_majors}"
            )

    allowed = {
        normalize_match_text(value)
        for value in selected_job_reference.get(
            "allowed_certifications",
            [],
        )
    }

    if not allowed and profile.certifications:
        raise ValueError(
            "허용 자격증이 없는데 자격증이 생성됨"
        )

    if allowed:
        invalid_certifications = [
            item.certificate_name
            for item in profile.certifications
            if normalize_match_text(item.certificate_name) not in allowed
        ]
        if invalid_certifications:
            raise ValueError(
                "직무기술서에서 선택되지 않은 자격증 생성: "
                f"{invalid_certifications}"
            )


# ============================================================
# 16. 실행 인자
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "직무 비종속 Profile Design과 matching.jsonl, 직무기술서를 "
            "결합해 적격 Profile×Job 조합만 합성합니다"
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="직무 정보가 없는 profile design JSONL",
    )
    parser.add_argument(
        "--matching",
        type=Path,
        required=True,
        help="job_subtitle별 eligible_major_categories/eligible_degrees JSONL",
    )
    parser.add_argument(
        "--examples-root",
        type=Path,
        default=Path("examples"),
    )
    parser.add_argument(
        "--job-reference-root",
        type=Path,
        default=Path("job_description_examples"),
        help="직무기술서 구조화 examples.jsonl 루트",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--error-output",
        type=Path,
        default=Path("output/synthesis_errors.jsonl"),
    )
    parser.add_argument(
        "--unmatched-job-output",
        type=Path,
        default=None,
        help="matching.jsonl과 연결되지 않은 직무기술서 목록 저장 경로",
    )
    parser.add_argument(
        "--job-subtitle",
        action="append",
        default=None,
        help=(
            "특정 job_subtitle만 생성. 여러 번 지정 가능. "
            "미지정 시 matching되는 모든 직무 사용"
        ),
    )
    parser.add_argument(
        "--max-jobs-per-profile",
        type=int,
        default=None,
        help=(
            "프로필당 생성할 최대 적격 직무 수. "
            "미지정 시 가능한 모든 직무기술서와 조합"
        ),
    )
    parser.add_argument(
        "--model",
        default=MODEL_NAME,
    )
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
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4000,
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--retry-error-rounds",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--start-line",
        type=int,
        default=1,
        help="profile JSONL 처리 시작 레코드 번호(1부터 시작)",
    )
    parser.add_argument(
        "--end-line",
        type=int,
        default=None,
        help="profile JSONL 처리 마지막 레코드 번호(양끝 포함)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="start/end 적용 후 profile 수 제한",
    )
    parser.add_argument(
        "--pair-limit",
        type=int,
        default=None,
        help="적격 조합 생성 후 실제 처리할 pair 수 제한(테스트용)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="모델을 띄우지 않고 조합 통계와 첫 번째 최종 프롬프트를 출력",
    )

    return parser.parse_args()


# ============================================================
# 17. 메인 실행
# ============================================================

def main() -> None:
    args = parse_args()

    if args.start_line < 1:
        raise ValueError("--start-line은 1 이상이어야 합니다")
    if (
        args.end_line is not None
        and args.end_line < args.start_line
    ):
        raise ValueError(
            "--end-line은 --start-line 이상이어야 합니다"
        )
    if (
        args.max_jobs_per_profile is not None
        and args.max_jobs_per_profile < 1
    ):
        raise ValueError(
            "--max-jobs-per-profile은 1 이상이어야 합니다"
        )

    all_profiles = [
        normalize_profile_design(record)
        for record in read_jsonl(args.input)
    ]
    if not all_profiles:
        raise ValueError("입력 profile JSONL에 레코드가 없습니다")

    for profile in all_profiles:
        validate_profile_design(profile)

    total_profiles = len(all_profiles)
    start_index = args.start_line - 1
    end_index = args.end_line
    profiles = all_profiles[start_index:end_index]

    if args.limit is not None:
        profiles = profiles[:args.limit]

    if not profiles:
        raise ValueError("선택된 profile이 없습니다")

    print(
        "[Profile 입력 범위] "
        f"전체 {total_profiles:,}개 중 "
        f"{args.start_line:,}~"
        f"{args.end_line if args.end_line is not None else total_profiles:,} "
        f"=> {len(profiles):,}개 사용"
    )

    matching_rules = load_matching_rules(args.matching)
    jobs, unmatched_jobs = load_job_units(
        job_reference_root=args.job_reference_root,
        matching_rules=matching_rules,
        only_job_subtitles=(
            set(args.job_subtitle)
            if args.job_subtitle
            else None
        ),
    )

    if args.unmatched_job_output is not None:
        for item in unmatched_jobs:
            append_jsonl(args.unmatched_job_output, item)

    print(
        "[직무기술서 매칭] "
        f"사용 가능 {len(jobs):,}건 / "
        f"matching 미연결 {len(unmatched_jobs):,}건"
    )

    pairs = build_generation_pairs(
        profiles=profiles,
        jobs=jobs,
        max_jobs_per_profile=args.max_jobs_per_profile,
    )

    if not pairs:
        raise ValueError(
            "matching.jsonl 조건을 만족하는 Profile×Job 조합이 없습니다"
        )

    print(
        "[적격 조합] "
        f"Profile {len(profiles):,}개 × Job Reference {len(jobs):,}건에서 "
        f"적격 pair {len(pairs):,}개 생성"
    )

    done = completed_generation_ids(args.output)
    pending_pairs = [
        pair
        for pair in pairs
        if pair.generation_id not in done
    ]

    if args.pair_limit is not None:
        pending_pairs = pending_pairs[:args.pair_limit]

    print(
        "[처리 대상] "
        f"완료 {len(pairs) - len([p for p in pairs if p.generation_id not in done]):,} / "
        f"이번 실행 pending {len(pending_pairs):,}"
    )

    if not pending_pairs:
        print("모든 적격 조합이 이미 생성되어 있습니다")
        return

    example_cache: dict[str, list[dict[str, Any]]] = {}

    def example_for(pair: GenerationPair) -> dict[str, Any]:
        job_code = pair.job.job_code
        if job_code not in example_cache:
            example_cache[job_code] = load_job_examples(
                examples_root=args.examples_root,
                job_code=job_code,
            )

        return select_one_job_example(
            examples=example_cache[job_code],
            job_subtitle=pair.job.job_subtitle,
            seed=(
                f"{pair.profile_design['combination_id']}::"
                f"{pair.job.job_reference_id}::few-shot"
            ),
        )

    def selected_reference_for(
        pair: GenerationPair,
    ) -> dict[str, Any]:
        return make_job_reference_selection(
            profile_design=pair.profile_design,
            job=pair.job,
        )

    if args.dry_run:
        first_pair = pending_pairs[0]
        selected_reference = selected_reference_for(first_pair)
        first_example = example_for(first_pair)

        print("\n[DRY RUN 첫 조합]")
        print(f"generation_id={first_pair.generation_id}")
        print(
            f"profile_id={first_pair.profile_design['combination_id']}"
        )
        print(f"job_subtitle={first_pair.job.job_subtitle}")
        print(
            f"job_reference_id={first_pair.job.job_reference_id}"
        )
        print("\n[최종 User Prompt]")
        print(
            make_user_prompt(
                pair=first_pair,
                example=first_example,
                selected_job_reference=selected_reference,
            )
        )
        return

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

    sampling_params = make_sampling_params(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
    )

    total_success_count = 0
    total_attempt_error_count = 0

    def run_generation_round(
        round_pairs: list[GenerationPair],
        retry_round: int,
    ) -> tuple[int, list[GenerationPair]]:
        round_success = 0
        failed_pairs: list[GenerationPair] = []
        processed_in_round = 0

        for batch_start in range(
            0,
            len(round_pairs),
            args.batch_size,
        ):
            batch_pairs = round_pairs[
                batch_start:batch_start + args.batch_size
            ]

            batch_examples: list[dict[str, Any]] = []
            batch_references: list[dict[str, Any]] = []
            preparable_pairs: list[GenerationPair] = []

            # 프롬프트 준비 단계 오류도 한 조합의 실패로 격리
            for pair in batch_pairs:
                try:
                    prepared_example = example_for(pair)
                    prepared_reference = selected_reference_for(pair)
                    batch_examples.append(prepared_example)
                    batch_references.append(prepared_reference)
                    preparable_pairs.append(pair)
                except Exception as prep_error:
                    failed_pairs.append(pair)
                    append_jsonl(
                        args.error_output,
                        {
                            "generation_id": pair.generation_id,
                            "profile_combination_id": (
                                pair.profile_design["combination_id"]
                            ),
                            "target_job": {
                                "job_reference_id": (
                                    pair.job.job_reference_id
                                ),
                                "job_subtitle": pair.job.job_subtitle,
                            },
                            "profile_design": pair.profile_design,
                            "retry_round": retry_round,
                            "stage": "prepare",
                            "error": (
                                f"{type(prep_error).__name__}: "
                                f"{prep_error}"
                            ),
                            "raw_output": "",
                        },
                    )

            if preparable_pairs:
                batch_results = run_batch(
                    llm=llm,
                    tokenizer=tokenizer,
                    pairs=preparable_pairs,
                    selected_examples=batch_examples,
                    selected_job_references=batch_references,
                    sampling_params=sampling_params,
                )

                for (
                    pair,
                    example,
                    selected_reference,
                    result,
                ) in zip(
                    preparable_pairs,
                    batch_examples,
                    batch_references,
                    batch_results,
                    strict=True,
                ):
                    profile, raw_output, error = result

                    if profile is not None:
                        try:
                            validate_generated_profile(
                                profile_design=pair.profile_design,
                                profile=profile,
                                selected_job_reference=selected_reference,
                            )
                        except Exception as validation_error:
                            error = (
                                f"{type(validation_error).__name__}: "
                                f"{validation_error}"
                            )
                            profile = None

                    generation_metadata = {
                        "model": args.model,
                        "example_ids": [
                            example.get("example_id", "unknown")
                        ],
                        "job_reference_id": (
                            pair.job.job_reference_id
                        ),
                        "job_subtitle": pair.job.job_subtitle,
                        "job_code": pair.job.job_code,
                        "matching_rule": pair.job.matching_rule,
                        "selected_job_reference": selected_reference,
                        "retry_round": retry_round,
                    }

                    if profile is not None:
                        append_jsonl(
                            args.output,
                            {
                                "generation_id": pair.generation_id,
                                "profile_combination_id": (
                                    pair.profile_design["combination_id"]
                                ),
                                "target_job": {
                                    "job_reference_id": (
                                        pair.job.job_reference_id
                                    ),
                                    "job_subtitle": (
                                        pair.job.job_subtitle
                                    ),
                                },
                                "profile_design": pair.profile_design,
                                "profile": profile.model_dump(
                                    mode="json"
                                ),
                                "generation": generation_metadata,
                            },
                        )
                        round_success += 1
                    else:
                        failed_pairs.append(pair)
                        append_jsonl(
                            args.error_output,
                            {
                                "generation_id": pair.generation_id,
                                "profile_combination_id": (
                                    pair.profile_design["combination_id"]
                                ),
                                "target_job": {
                                    "job_reference_id": (
                                        pair.job.job_reference_id
                                    ),
                                    "job_subtitle": (
                                        pair.job.job_subtitle
                                    ),
                                },
                                "profile_design": pair.profile_design,
                                "generation": generation_metadata,
                                "retry_round": retry_round,
                                "stage": "generation_or_validation",
                                "error": error,
                                "raw_output": raw_output,
                            },
                        )

            processed_in_round += len(batch_pairs)
            remaining = len(round_pairs) - processed_in_round
            label = (
                "1차 생성"
                if retry_round == 0
                else f"재시도 {retry_round}"
            )
            print(
                f"[{label}] "
                f"성공 {round_success:,} / "
                f"오류 {len(failed_pairs):,} / "
                f"남음 {remaining:,}"
            )

        return round_success, failed_pairs

    first_success, failed_pairs = run_generation_round(
        round_pairs=pending_pairs,
        retry_round=0,
    )
    total_success_count += first_success
    total_attempt_error_count += len(failed_pairs)

    print("\n[1차 생성 완료]")
    print(f"성공: {first_success:,}")
    print(f"오류: {len(failed_pairs):,}")

    for retry_round in range(
        1,
        args.retry_error_rounds + 1,
    ):
        if not failed_pairs:
            break

        retry_targets = failed_pairs
        print(
            f"\n[오류 재시도 {retry_round}/"
            f"{args.retry_error_rounds}]"
        )
        print(f"재생성 대상: {len(retry_targets):,}개")

        retry_success, failed_pairs = run_generation_round(
            round_pairs=retry_targets,
            retry_round=retry_round,
        )
        total_success_count += retry_success
        total_attempt_error_count += len(failed_pairs)

        print(
            f"[재시도 {retry_round} 완료] "
            f"복구 성공 {retry_success:,} / "
            f"여전히 오류 {len(failed_pairs):,}"
        )

    print("\n[합성 최종 완료]")
    print(f"이번 실행 최종 성공: {total_success_count:,}")
    print(f"최종 미해결 오류: {len(failed_pairs):,}")
    print(f"누적 실패 시도 횟수: {total_attempt_error_count:,}")
    print(f"출력: {args.output}")
    print(f"오류 이력 출력: {args.error_output}")

    if failed_pairs:
        print("\n[최종 미해결 generation_id]")
        for pair in failed_pairs[:50]:
            print(f"- {pair.generation_id}")
        if len(failed_pairs) > 50:
            print(f"... 외 {len(failed_pairs) - 50:,}개")


if __name__ == "__main__":
    main()
