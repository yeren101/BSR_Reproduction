# 中文阅读说明：目标模型评测调度
# 输入/输出：逐个启动evaluate.py，减少同时加载多模型造成的显存占用。
# 核对重点：目标模型列表决定矩阵列数，不代表这些模型都参与攻击生成。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Repeat/resume evaluation of an existing attack directory without regenerating its images."""
import argparse, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    "inception_v3",
    "inception_v4",
    "inception_resnet_v2",
    "resnet_v2",
    "ens3_adv_inception_v3",
    "ens4_adv_inception_v3",
    "ens_adv_inception_resnet_v2",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--batch", type=int, default=5)
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    a = p.parse_args()
    elapsed = {}
    for model in a.models:
        t = time.perf_counter()
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/evaluate.py"),
                "--run",
                a.run,
                "--data",
                a.data,
                "--model",
                model,
                "--batch",
                str(a.batch),
            ],
            check=True,
        )
        elapsed[model] = time.perf_counter() - t
    (Path(a.run) / "evaluation_seconds.json").write_text(json.dumps(elapsed, indent=2))


if __name__ == "__main__":
    main()
