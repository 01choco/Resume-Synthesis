#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/output}"
FACTORIAL_DIR="${FACTORIAL_DIR:-${OUTPUT_ROOT}/factorial}"
FILTER_DIR="${FILTER_DIR:-${OUTPUT_ROOT}/llm_filtered}"

RANDOM_SEED="${RANDOM_SEED:-42}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-32B}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
BATCH_SIZE="${BATCH_SIZE:-128}"

mkdir -p "${FACTORIAL_DIR}" "${FILTER_DIR}"

echo "============================================================"
echo "[1/2] 사람 factorial profile 생성"
echo "============================================================"
"${PYTHON_BIN}" "${SCRIPT_DIR}/profile_factorial_generator.py" \
  --output-directory "${FACTORIAL_DIR}" \
  --random-seed "${RANDOM_SEED}"

FACTORIAL_CSV="${FACTORIAL_DIR}/factorial_profiles.csv"

if [[ ! -f "${FACTORIAL_CSV}" ]]; then
  echo "오류: factorial CSV가 생성되지 않았습니다: ${FACTORIAL_CSV}" >&2
  exit 1
fi

echo
echo "============================================================"
echo "[2/2] vLLM 현실성 필터링"
echo "============================================================"
"${PYTHON_BIN}" "${SCRIPT_DIR}/llm_filter_profiles.py" \
  --input "${FACTORIAL_CSV}" \
  --output-dir "${FILTER_DIR}" \
  --model "${MODEL_NAME}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --batch-size "${BATCH_SIZE}"

echo
echo "============================================================"
echo "완료"
echo "============================================================"
echo "전체 factorial : ${FACTORIAL_CSV}"
echo "LLM 통과 조합  : ${FILTER_DIR}/passed.jsonl"
echo "LLM 제외 조합  : ${FILTER_DIR}/rejected.jsonl"
echo "LLM 평가 전체  : ${FILTER_DIR}/all_evaluated.jsonl"
echo "LLM 오류       : ${FILTER_DIR}/eval_errors.jsonl"
