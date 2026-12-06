#!/usr/bin/env bash
# 中文阅读说明：组合基础实验任务，先检查现有完整结果以避免重复运行。
# 运行失败会停止，不把目录存在等同于完成。

# Selected scope only: Table1 without PAM (20) plus Inc-v3 MI/BS/BR (3).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PHASE="${1:-smoke}"
case "$PHASE" in smoke|full) ;; *) echo 'Usage: bash scripts/run_core_suite.sh smoke|full'; exit 2;; esac
: "${CONDA_PREFIX:?Run conda activate bsr-tf25 first}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
command -v nvidia-smi >/dev/null
python -c 'import tensorflow as tf; assert tf.config.list_physical_devices("GPU"), "TensorFlow cannot see a CUDA GPU"'
# This suite fixes the requested author configuration and avoids stale overrides.
unset BATCH COPIES BLOCKS SEED LABEL_MODE GRADIENT_CHUNK ALLOW_UNVERIFIED_COMPOSITION BSR_DATA
export SEED=0 LABEL_MODE=prediction GRADIENT_CHUNK=0
if [ "$PHASE" = smoke ]; then
  python scripts/assets.py --subset 40 --smoke-dir assets/core_smoke40
  export BSR_DATA="$ROOT/assets/core_smoke40"
  N_IMAGES=40
else
  python scripts/assets.py --subset 10
  N_IMAGES=1000
fi
SUITE="$ROOT/runs/suites/${PHASE}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
mkdir -p "$SUITE"
exec > >(tee -a "$SUITE/console.log") 2>&1
CURRENT=starting
trap 'printf "failed=%s\n" "$CURRENT" > "$SUITE/FAILED"' ERR
printf 'phase=%s images_per_run=%s table1_runs=20 extra_ablation_runs=3\n' "$PHASE" "$N_IMAGES" > "$SUITE/config.txt"
printf 'source,method,status\n' > "$SUITE/completed.csv"
echo "Suite directory: $SUITE"
for SOURCE in inception_v3 inception_v4 inception_resnet_v2 resnet_v2; do
  for METHOD in DIM TIM SIM Admix BSR; do
    CURRENT="$SOURCE/$METHOD"
    echo "Starting $CURRENT ($N_IMAGES images)"
    bash scripts/run.sh "$PHASE" "$SOURCE" official "$METHOD"
    printf '%s,%s,completed\n' "$SOURCE" "$METHOD" >> "$SUITE/completed.csv"
  done
done
# The Inc-v3 BSR ablation is reused from Table1, rather than generated again.
for METHOD in MI BS BR; do
  CURRENT="inception_v3/$METHOD"
  echo "Starting $CURRENT ($N_IMAGES images)"
  bash scripts/run.sh "$PHASE" inception_v3 official "$METHOD"
  printf 'inception_v3,%s,completed\n' "$METHOD" >> "$SUITE/completed.csv"
done
touch "$SUITE/SUITE_COMPLETE"
echo "All 23 selected runs completed: $SUITE"
