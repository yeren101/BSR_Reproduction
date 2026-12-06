#!/usr/bin/env bash
# 中文阅读说明：服务器初次准备入口：检查硬件，创建核心环境并准备兼容代码。
# 真实GPU运行仍依赖宿主驱动、完整数据与检查点。

set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/bootstrap_conda.sh
if ! conda env list | awk '{print $1}' | grep -qx bsr-tf25; then
  conda env create -f environment-conda.yml
fi
eval "$(conda shell.bash hook)"
conda activate bsr-tf25
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c 'import hashlib,pathlib; p=pathlib.Path("vendor/wheels/keras_nightly-2.5.0.dev2021032900-py2.py3-none-any.whl"); assert hashlib.sha256(p.read_bytes()).hexdigest()=="6ba70f738f4008222de7e7fdd5b2b18c48c49b897a9fca54c844854e25964011", "keras-nightly wheel missing or modified"'
# Run even when the Conda prefix already exists after an interrupted pip phase.
python -m pip install --find-links "$PWD/vendor/wheels" -r requirements-tf25.txt
python -m pip check
python scripts/assets.py --subset 10
python scripts/prepare_code.py
python scripts/check_checkpoints.py
python -c 'import tensorflow as tf; print("TensorFlow", tf.__version__); print("GPUs", tf.config.list_physical_devices("GPU")); assert tf.config.list_physical_devices("GPU"), "CUDA not detected; check driver and CUDA/cuDNN libraries"'
echo 'Setup complete. Run: conda activate bsr-tf25; bash scripts/run.sh smoke inception_v3 official'
