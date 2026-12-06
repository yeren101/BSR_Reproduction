#!/usr/bin/env bash
# 中文阅读说明：基础单源实验入口：记录环境、源代码、参数与输入清单后执行攻击和评测。
# official采用作者截断正态角度配置；bounded24是另行定义的均匀角度模式。
# COMPLETE只在攻击、评测和算子样本生成均成功后写入。

set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PHASE="${1:-smoke}"
SOURCE="${2:-inception_v3}"
MODE="${3:-official}"
export BSR_METHOD="${4:-BSR}"
export BSR_SEED="${SEED:-0}"
export BSR_LABEL_MODE="${LABEL_MODE:-prediction}"
case "$BSR_LABEL_MODE" in prediction|truth) ;; *) exit 2;; esac
case "$BSR_METHOD" in BSR|MI|BS|BR|DIM|TIM|SIM|Admix|Admix-TI-DIM|BSR-DIM|BSR-TIM|BSR-SIM|BSR-Admix|BSR-TI-DIM|BSR-SI-TI-DIM|PAM|BSR-PAM|PAM-TI-DIM) ;; *) exit 2;; esac
case "$BSR_METHOD" in *Admix*) DEFAULT_BATCH=8;; DIM|TIM|SIM) DEFAULT_BATCH=10;; *) DEFAULT_BATCH=5;; esac
export BATCH="${BATCH:-$DEFAULT_BATCH}"
if [ "$BSR_METHOD" = MI ]; then export COPIES=1; fi
case "$PHASE" in smoke) DATA="$ROOT/assets/smoke";; full) DATA="$ROOT/assets/dev_data";; *) echo 'phase: smoke|full'; exit 2;; esac
DATA="${BSR_DATA:-$DATA}"
case "$SOURCE" in inception_v3|inception_v4|inception_resnet_v2|resnet_v2) ;; *) exit 2;; esac
case "$MODE" in official) ANGLE=0.2; export BSR_ANGLE_MODE=truncated;; bounded24) ANGLE=0.4188790204786391; export BSR_ANGLE_MODE=uniform;; *) exit 2;; esac
RUN="$ROOT/runs/${PHASE}_${SOURCE}_${MODE}_${BSR_METHOD}_${BSR_LABEL_MODE}_seed${BSR_SEED}_n${BLOCKS:-2}_N${COPIES:-20}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
mkdir -p "$RUN/adversarial" "$RUN/metrics"
exec > >(tee -a "$RUN/console.log") 2>&1
STAGE=preflight
trap 'printf "stage=%s exit=%s\n" "$STAGE" "$?" > "$RUN/FAILED"' ERR
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$ROOT/upstream${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="${CONDA_PREFIX:?Activate bsr-tf25 first}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export BSR_LABELS="$DATA/val_rs.csv"
python scripts/prepare_code.py
nvidia-smi > "$RUN/nvidia-smi.txt"
python -m pip freeze > "$RUN/pip-freeze.txt"
conda list --explicit > "$RUN/conda-explicit.txt"
cp SOURCE_COMMIT.txt environment.yml "$RUN/"
cp assets/manifest.json "$RUN/input_manifest.json"
cp "$DATA/val_rs.csv" "$RUN/labels.csv"
cp -r runtime "$RUN/runtime_snapshot"
cp scripts/attack_table12.py "$RUN/attack_table12_snapshot.py"
python -c 'import tensorflow as tf; g=tf.config.list_physical_devices("GPU"); print(g); assert g, "No TensorFlow GPU detected"'
printf '%s\n' "phase=$PHASE source=$SOURCE mode=$MODE method=$BSR_METHOD label=$BSR_LABEL_MODE seed=$BSR_SEED batch=${BATCH:-1} copies=${COPIES:-20} blocks=${BLOCKS:-2} angle=$ANGLE" > "$RUN/config.txt"
printf '%s\n' "zero_gradient_policy=${BSR_ZERO_GRAD_POLICY:-error}" >> "$RUN/config.txt"
START=$SECONDS
STAGE=attack
case "$BSR_METHOD" in
 BSR|MI|BS|BR)
 python -u "runtime/attack_${SOURCE}.py" --input_dir="$DATA/val_rs" --checkpoint_path="$ROOT/assets/models" --output_dir="$RUN/adversarial" --batch_size="$BATCH" --num_copies="${COPIES:-20}" --num_block="${BLOCKS:-2}" --max_angles="$ANGLE" --max_epsilon=16 --num_iter=10 --momentum=1 ;;
 *)
 if [ "$MODE" != official ] || [ "$BSR_LABEL_MODE" != prediction ]; then echo 'Table1/2 integration requires official code mode and source-prediction labels'; exit 2; fi
 EXTRA_ARGS=()
 if [ "${ALLOW_UNVERIFIED_COMPOSITION:-0}" = 1 ]; then EXTRA_ARGS+=(--allow-unverified-composition); fi
 python -u scripts/attack_table12.py --method "$BSR_METHOD" --source "$SOURCE" --data "$DATA" --output "$RUN" --batch "$BATCH" --seed "$BSR_SEED" --gradient-chunk "${GRADIENT_CHUNK:-0}" --zero-gradient-policy "${BSR_ZERO_GRAD_POLICY:-error}" "${EXTRA_ARGS[@]}" ;;
esac
printf '%s\n' "$((SECONDS-START))" > "$RUN/attack_seconds.txt"
STAGE=evaluation
python -u scripts/evaluate_all.py --run "$RUN" --data "$DATA" --batch "${EVAL_BATCH:-5}"
touch "$RUN/EVALUATION_COMPLETE"
STAGE=samples
python scripts/samples.py --data "$DATA" --out "$ROOT/samples/${RUN##*/}" --count 5 --angle "$ANGLE" --mode "$BSR_ANGLE_MODE" --blocks "${BLOCKS:-2}" --seed "$BSR_SEED"
touch "$RUN/COMPLETE"
echo "Completed: $RUN"
