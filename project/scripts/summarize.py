# 中文阅读说明：已有指标的轻量汇总
# 输入/输出：读取已落盘metrics文件并导出便于比较的表。
# 核对重点：没有原始记录的格子应缺失，不填示意数字。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Combine actual run metrics without confusing diagnostic runs with paper experiments."""
import argparse, csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--output", default=str(ROOT / "results/summary.csv"))
    a = p.parse_args()
    rows = []
    for run in sorted(Path(a.runs).iterdir()):
        if not run.is_dir():
            continue
        cfg = (
            (run / "config.txt").read_text().strip()
            if (run / "config.txt").exists()
            else "diagnostic or external run; inspect metadata"
        )
        for f in sorted((run / "metrics").glob("*.json")):
            m = json.loads(f.read_text())
            rows.append(
                dict(
                    run=run.name,
                    complete=(run / "COMPLETE").exists(),
                    config=cfg,
                    model=m["model"],
                    n=m["n"],
                    clean_accuracy_pct=100 * m["clean_accuracy"],
                    asr_all_pct=100 * m["asr_all"],
                    asr_clean_correct_pct=(
                        100 * m["asr_clean_correct"] if m["asr_clean_correct"] is not None else ""
                    ),
                    max_linf_uint8=m["max_linf_uint8"],
                )
            )
    assert rows, "No completed model metrics to summarize"
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Wrote", len(rows), "model/run rows:", out)


if __name__ == "__main__":
    main()
