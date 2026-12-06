# 中文阅读说明：论文表1/2的任务入口
# 输入/输出：生成源模型与攻击方法的任务组合，并按需启动执行。
# 核对重点：先看计划与缺失项，再决定实际运行。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Plan or execute table matrices, refusing missing recipes before GPU work starts."""
import argparse, json, os, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE1 = ["DIM", "TIM", "SIM", "Admix", "PAM", "BSR"]
TABLE2 = [
    "BSR-DIM",
    "BSR-TIM",
    "BSR-SIM",
    "BSR-Admix",
    "BSR-PAM",
    "Admix-TI-DIM",
    "PAM-TI-DIM",
    "BSR-TI-DIM",
    "BSR-SI-TI-DIM",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--table", choices=["1", "2"], required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--only-available", action="store_true")
    p.add_argument("--diagnostic-compositions", action="store_true")
    p.add_argument("--data")
    a = p.parse_args()
    rows = []
    sources = (
        ["inception_v3", "inception_v4", "inception_resnet_v2", "resnet_v2"]
        if a.table == "1"
        else ["inception_v3"]
    )
    for source in sources:
        for method in TABLE1 if a.table == "1" else TABLE2:
            blocked = (
                "author PAM implementation and BSR semantics predictor unavailable"
                if "PAM" in method
                else (
                    "BSR combination order unconfirmed"
                    if method.startswith("BSR-") and not a.diagnostic_compositions
                    else None
                )
            )
            rows.append(dict(source=source, method=method, blocked=blocked))
    print(json.dumps(rows, indent=2))
    if not a.execute:
        return
    blocked = [r for r in rows if r["blocked"]]
    if blocked and not a.only_available:
        raise SystemExit(
            "Matrix contains blocked recipes. No experiment launched. --only-available explicitly skips them; --diagnostic-compositions permits labeled engineering compositions."
        )
    env = os.environ.copy()
    if a.data:
        env["BSR_DATA"] = str(Path(a.data).resolve())
    if a.diagnostic_compositions:
        env["ALLOW_UNVERIFIED_COMPOSITION"] = "1"
    for row in rows:
        if row["blocked"]:
            continue
        subprocess.run(
            [
                "bash",
                str(ROOT / "scripts/run.sh"),
                "full",
                row["source"],
                "official",
                row["method"],
            ],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
