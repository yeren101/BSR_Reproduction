#!/usr/bin/env bash
# 中文阅读说明：安装独立防御环境，不升级bsr-tf25中的依赖。
# 安装库不等于拥有作者权重，权重仍由资源准备入口核验。

set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/bootstrap_conda.sh
eval "$(conda shell.bash hook)"
if ! conda env list | awk '{print $1}' | grep -qx bsr-defenses; then
  conda create -n bsr-defenses -c conda-forge python=3.10 pip -y
fi
conda run --no-capture-output -n bsr-defenses python -m pip install -r requirements-defenses.txt
conda run -n bsr-defenses python -m pip check
conda run -n bsr-tf25 python scripts/prepare_defenses.py
conda run -n bsr-tf25 python scripts/prepare_nips_weights.py
conda run -n bsr-defenses python -c 'import torch; print(torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available(), "CUDA unavailable in defense environment"'
echo 'Defense adapters ready. See 官方方法整合与缺口报告.md for exact recipes and unresolved BSR settings.'
