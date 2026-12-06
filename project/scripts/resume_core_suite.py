# 中文阅读说明：基础实验断点续跑
# 输入/输出：结合完成标记、图像数量和指标校验复用已有完整运行。
# 核对重点：不得仅凭目录存在就判定成功，也不得与其他GPU任务冲突。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Resume the 23 core groups, validating completed 1000-image outputs first."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["inception_v3", "inception_v4", "inception_resnet_v2", "resnet_v2"]
GROUPS = [(s, m) for s in SOURCES for m in ["DIM", "TIM", "SIM", "Admix", "BSR"]]
GROUPS += [("inception_v3", m) for m in ["MI", "BS", "BR"]]
MODELS = [
    "inception_v3",
    "inception_v4",
    "inception_resnet_v2",
    "resnet_v2",
    "ens3_adv_inception_v3",
    "ens4_adv_inception_v3",
    "ens_adv_inception_resnet_v2",
]


def valid_run(path, source, method):
    try:
        if not (path / "COMPLETE").is_file():
            return False
        cfg = dict(
            item.split("=", 1) for item in (path / "config.txt").read_text().split() if "=" in item
        )
        expected = dict(
            phase="full",
            source=source,
            method=method,
            mode="official",
            label="prediction",
            seed="0",
            blocks="2",
            angle="0.2",
        )
        expected["batch"] = (
            "8" if method == "Admix" else "10" if method in ["DIM", "TIM", "SIM"] else "5"
        )
        expected["copies"] = "1" if method == "MI" else "20"
        if any(cfg.get(k) != v for k, v in expected.items()):
            return False
        if len(list((path / "adversarial").glob("*.png"))) != 1000:
            return False
        if (path / "config.json").is_file():
            meta = json.loads((path / "config.json").read_text())
            if meta.get("n") != 1000 or meta.get("gradient_chunk", 0) != 0:
                return False
        for model in MODELS:
            metric = json.loads((path / "metrics" / (model + ".json")).read_text())
            if metric["n"] != 1000 or metric["max_linf_uint8"] > 16:
                return False
            if not (path / "metrics" / (model + ".csv")).is_file():
                return False
        return True
    except (OSError, ValueError, KeyError):
        return False


def active_jobs():
    found = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            if (proc / "cwd").resolve() != ROOT.resolve():
                continue
            args = (proc / "cmdline").read_bytes().split(b"\0")
            names = {Path(a.decode(errors="replace")).name for a in args if a}
            if names & {
                "run_core_suite.sh",
                "run.sh",
                "attack_table12.py",
                "evaluate_all.py",
                "evaluate.py",
            } or any(n.startswith("attack_") and n.endswith(".py") for n in names):
                found.append((proc.name, b" ".join(args).decode(errors="replace")))
        except OSError:
            continue
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zero-gradient-policy", choices=["error", "zero"], default="error")
    args = parser.parse_args()
    if sys.platform != "linux" or not os.environ.get("CONDA_PREFIX"):
        raise SystemExit("Run through conda run -n bsr-tf25 on the Linux server")
    import fcntl

    lock = (ROOT / "runs/.core_recovery.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another recovery process is running")
    jobs = active_jobs()
    if jobs:
        raise SystemExit("Existing experiment processes found; not starting another:\n" + str(jobs))
    suites = sorted((ROOT / "runs/suites").glob("full_*"), key=lambda p: p.name)
    if not suites or not (suites[-1] / "FAILED").is_file():
        raise SystemExit("Latest full suite is not marked FAILED; inspect it before recovery")
    previous = suites[-1]
    with (previous / "completed.csv").open() as stream:
        marked = {
            (r["source"], r["method"]) for r in csv.DictReader(stream) if r["status"] == "completed"
        }
    reused = {}
    for source, method in GROUPS:
        if (source, method) not in marked:
            continue
        for path in sorted(
            (ROOT / "runs").glob("full_%s_official_%s_prediction_*" % (source, method)),
            key=lambda p: p.name,
            reverse=True,
        ):
            if valid_run(path, source, method):
                reused[source, method] = str(path)
                break
    stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    suite = ROOT / "runs/suites" / ("full_%s_%s" % (stamp, os.getpid()))
    suite.mkdir()
    (suite / "reused_runs.json").write_text(
        json.dumps({s + "/" + m: p for (s, m), p in reused.items()}, indent=2)
    )
    (suite / "recovery_config.json").write_text(
        json.dumps(
            dict(
                resume_from=str(previous),
                zero_gradient_policy=args.zero_gradient_policy,
                images_per_run=1000,
                groups=23,
            ),
            indent=2,
        )
    )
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
    env["LD_LIBRARY_PATH"] = (
        env["CONDA_PREFIX"]
        + "/lib"
        + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    )
    print("Suite directory:", suite, flush=True)
    print(
        "Reused verified groups:",
        len(reused),
        "; pending:",
        23 - len(reused),
        "; zero-gradient policy:",
        args.zero_gradient_policy,
        flush=True,
    )
    with (suite / "completed.csv").open("w", newline="") as stream, (suite / "console.log").open(
        "w"
    ) as log:
        writer = csv.writer(stream)
        writer.writerow(["source", "method", "status"])
        stream.flush()
        for source, method in GROUPS:
            if (source, method) in reused:
                print("Reused", source, method, flush=True)
            else:
                print("Starting %s/%s (1000 images)" % (source, method), flush=True)
                command = ["bash", "scripts/run.sh", "full", source, "official", method]
                proc = subprocess.Popen(
                    command,
                    cwd=str(ROOT),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                )
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                status = proc.wait()
                if status:
                    (suite / "FAILED").write_text("failed=%s/%s\n" % (source, method))
                    return status
            writer.writerow([source, method, "completed"])
            stream.flush()
    (suite / "SUITE_COMPLETE").touch()
    print("All 23 selected runs completed:", suite, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
