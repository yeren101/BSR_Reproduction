#!/usr/bin/env bash
# 中文阅读说明：配对数据准备入口：plan、generate、extract、compose、recenter、review。
# 第一个参数100选择每组100张；默认1000保留旧调用兼容性。
# 阶段失败立即停止；最后只产生待审核图像，不能自动签署人工审核。

set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/bootstrap_conda.sh
COUNT="${1:-1000}"
case "$COUNT" in 100|500|1000) ;; *) echo 'Count must be 100, 500 or 1000'; exit 2;; esac
for stage in plan generate extract compose recenter review; do
    echo "PAIRED_DATA_STAGE=$stage"
    conda run --no-capture-output -n bsr-subjects python scripts/paired_subject_assets.py "$stage" --count "$COUNT"
done
echo 'CANDIDATES_READY_FOR_REVIEW; review all sheets before approval and BSR attacks.'
