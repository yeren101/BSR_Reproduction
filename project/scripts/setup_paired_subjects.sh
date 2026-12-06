#!/usr/bin/env bash
# 中文阅读说明：准备生成与分割用的Python3.10/Torch环境。
# 模型权重单独下载；不要在旧论文复现实验环境里直接pip升级。

set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/bootstrap_conda.sh
if ! conda list -n bsr-subjects --json >/dev/null 2>&1; then
    conda create -y -n bsr-subjects -c conda-forge python=3.10 pip
fi
conda run --no-capture-output -n bsr-subjects python -m pip install -r requirements-paired-subjects.txt
conda run -n bsr-subjects python -m pip check
conda run -n bsr-subjects python -c 'import torch; print(torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()'
echo 'bsr-subjects ready; prepare_paired_models.py downloads the new model assets separately.'
