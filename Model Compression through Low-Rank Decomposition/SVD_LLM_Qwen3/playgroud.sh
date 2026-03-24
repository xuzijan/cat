#!/bin/bash
set -euo pipefail

# Single-run launcher (one experiment per run).
# Default: SkipCat @ ~20% compression equivalent.
PYTHON_BIN="${PYTHON_BIN:-/home/xuzijian/miniforge3/envs/svd-llm/bin/python}"
MODEL_PATH="${MODEL_PATH:-/data/Qwen3-8B}"
MODE="${MODE:-skipcat}"
TARGET_RATE="${TARGET_RATE:-0.652}"
CALIB_NUM="${CALIB_NUM:-256}"
GPU_ID="${GPU_ID:-6}"
INTERMEDIATE_ROOT="${INTERMEDIATE_ROOT:-/data/xuzijian/skipcat_intermediate_single}"
RESULT_ROOT="${RESULT_ROOT:-/home/xuzijian/cat}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "======================================================="
echo "[START] $(date '+%F %T')"
echo "[INFO] mode=${MODE} target_rate=${TARGET_RATE} calib_num=${CALIB_NUM} gpu=${GPU_ID}"
echo "[INFO] model=${MODEL_PATH}"
echo "[INFO] intermediate_root=${INTERMEDIATE_ROOT}"
echo "[INFO] result_root=${RESULT_ROOT}"
echo "======================================================="

if [ ! -x "${PYTHON_BIN}" ]; then
  echo "[ERROR] Python not executable: ${PYTHON_BIN}"
  exit 1
fi

if [ ! -d "${MODEL_PATH}" ]; then
  echo "[ERROR] Model path does not exist: ${MODEL_PATH}"
  exit 1
fi

mkdir -p "${INTERMEDIATE_ROOT}" "${RESULT_ROOT}"
cd "${SCRIPT_DIR}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" playground_svd_llm_qwen3.py \
  --model="${MODEL_PATH}" \
  --mode="${MODE}" \
  --target_rate="${TARGET_RATE}" \
  --intermediate_root="${INTERMEDIATE_ROOT}" \
  --result_root="${RESULT_ROOT}" \
  --calib_num="${CALIB_NUM}"

echo "======================================================="
echo "[DONE] $(date '+%F %T')"
echo "[INFO] Finished mode=${MODE} target_rate=${TARGET_RATE}"
echo "======================================================="