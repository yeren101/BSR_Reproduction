#!/usr/bin/env bash
# 中文阅读说明：每组100张的快捷入口，复用现有模型和隔离环境。
# prepare准备图像；approve必须在人工审核后执行；attack才运行12组BSR。
# 不安装新依赖，不自动下载模型；数据与旧1000张目录分开。

# Use existing model assets and environments; no installation or downloads.
set -euo pipefail
cd "$(dirname "$0")/.."
PROJECT="$PWD"
MODE="${1:-plan}"
CONDA_EXE="${BSR_CONDA_EXE:-/opt/conda/bin/conda}"
case "$MODE" in
  attack)
    exec "$CONDA_EXE" run --no-capture-output -n bsr-tf25 python scripts/run_paired_bsr.py --count 100 --execute
    ;;
  plan|prepare|approve) ;;
  *) echo 'Usage: bash scripts/run_paired_100.sh plan|prepare|approve REVIEWER|attack'; exit 2 ;;
esac
if [ "$MODE" = approve ] && [ -z "${2:-}" ]; then
  echo 'Review all five contact sheets first; then supply your reviewer name.'
  exit 2
fi
if [ -z "${SUBJECT_PYTHON:-}" ]; then
  for candidate in "${BSR_WORKSPACE:-/home/jovyan/work/bsr}/envs/bsr-subjects/bin/python" "$PROJECT/envs/bsr-subjects/bin/python" /root/miniforge3/envs/bsr-subjects/bin/python "$PROJECT/../BSR_paired_1000/envs/bsr-subjects/bin/python"; do
    if [ -x "$candidate" ] && "$candidate" -c 'import sys; assert sys.version_info[:2] == (3,10)' >/dev/null 2>&1; then
      SUBJECT_PYTHON="$candidate"
      break
    fi
  done
fi
if [ -z "${SUBJECT_PYTHON:-}" ] || [ ! -x "$SUBJECT_PYTHON" ]; then
  echo 'Set SUBJECT_PYTHON to the existing Python 3.10 environment used for paired image generation.'
  exit 2
fi
echo "Existing subject Python: $SUBJECT_PYTHON"
case "$MODE" in
  plan) "$SUBJECT_PYTHON" scripts/paired_subject_assets.py plan --count 100 ;;
  prepare)
    mkdir -p assets/paired_bsr_100/logs
    for stage in plan generate extract compose recenter review; do
      "$SUBJECT_PYTHON" -u scripts/paired_subject_assets.py "$stage" --count 100 2>&1 | tee "assets/paired_bsr_100/logs/$stage.log"
    done
    echo 'Review assets/paired_bsr_100/review/index.html and all five sheets, then run approve.'
    ;;
  approve)
    "$SUBJECT_PYTHON" scripts/paired_subject_assets.py approve --count 100 --reviewer "$2" --confirm-all-reviewed
    ;;
esac
