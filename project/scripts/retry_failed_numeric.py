# 中文阅读说明：数值失败的定向重试
# 输入/输出：读取失败诊断，只重跑指定问题配置。
# 核对重点：保留失败现场，NaN或越界图像不能直接保存并计入ASR。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Retry only the failed full-suite group in a new run, retaining prior results."""
import os
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zero-gradient-policy", choices=["error", "zero"], default="error")
    args = parser.parse_args()
    suites = sorted((ROOT / "runs/suites").glob("full_*"), key=lambda p: p.name)
    if not suites:
        raise SystemExit("No full suite found")
    suite = suites[-1]
    marker = suite / "FAILED"
    if not marker.is_file() or (suite / "SUITE_COMPLETE").exists():
        raise SystemExit(
            "Latest full suite is not marked failed; do not start a concurrent retry: " + str(suite)
        )
    text = marker.read_text().strip()
    pair = (
        text.removeprefix("failed=")
        if sys.version_info >= (3, 9)
        else text[len("failed=") :] if text.startswith("failed=") else ""
    )
    source, separator, method = pair.partition("/")
    if (
        not separator
        or source not in ["inception_v3", "inception_v4", "inception_resnet_v2", "resnet_v2"]
        or method not in ["DIM", "TIM", "SIM", "Admix", "BSR", "MI", "BS", "BR"]
    ):
        raise SystemExit("Cannot identify failed core group: " + repr(text))
    env = os.environ.copy()
    for key in [
        "BATCH",
        "COPIES",
        "BLOCKS",
        "BSR_DATA",
        "SEED",
        "LABEL_MODE",
        "GRADIENT_CHUNK",
        "ALLOW_UNVERIFIED_COMPOSITION",
        "EVAL_BATCH",
    ]:
        env.pop(key, None)
    env.update(
        SEED="0",
        LABEL_MODE="prediction",
        GRADIENT_CHUNK="0",
        BSR_ZERO_GRAD_POLICY=args.zero_gradient_policy,
    )
    print(
        "Retry only %s/%s with 1000 images; prior output directories retained. Suite: %s"
        % (source, method, suite),
        flush=True,
    )
    return subprocess.call(
        ["bash", "scripts/run.sh", "full", source, "official", method], cwd=str(ROOT), env=env
    )


if __name__ == "__main__":
    sys.exit(main())
