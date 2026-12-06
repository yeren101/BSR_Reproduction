#!/usr/bin/env bash
# 中文阅读说明：按表2、5、6、7、3、4依次启动扩展实验。
# --continue-on-oom只允许记录明确显存不足后继续，缺口不会冒充完成。

# Only remaining paper tables; new adaptive-cut experiments are not included.
set -euo pipefail
cd "$(dirname "$0")/.."
phase="${1:-full}"
if [[ $# -gt 0 ]]; then shift; fi
case "$phase" in full|smoke) ;; *) echo 'Usage: bash scripts/run_remaining_in_order.sh [full|smoke]'; exit 2;; esac
: "${CONDA_PREFIX:?Launch via conda run -n bsr-tf25}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for table in 2 5 6 7 3 4; do
    echo "Starting table $table phase=$phase at $(date -u +%Y%m%dT%H%M%SZ)"
    python -u scripts/run_remaining.py --table "$table" --phase "$phase" --execute "$@"
    if [[ -f "runs/remaining_${phase}_v3/COMPLETE_$table" ]]; then
        echo "Completed table $table phase=$phase"
    else
        echo "Finished table $table phase=$phase WITH GAPS; see status_$table.json"
    fi
done
all_complete=true
for table in 2 5 6 7 3 4; do
    [[ -f "runs/remaining_${phase}_v3/COMPLETE_$table" ]] || all_complete=false
done
if "$all_complete"; then
    echo 'ALL_REMAINING_TABLES_COMPLETE (available non-PAM rows only)'
else
    echo 'REMAINING_TABLES_FINISHED_WITH_GAPS (inspect status_*.json and skipped_*.json)'
fi
