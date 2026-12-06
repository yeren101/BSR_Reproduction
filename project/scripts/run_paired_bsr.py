# 中文阅读说明：三组配对实验的攻击和统计
# 输入/输出：验证人工审核清单，运行12组BSR，输出48项ASR及配对差值。
# 核对重点：--count 100对应独立目录；对角线12项白盒，另36项是迁移评测。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""12 BSR attacks and 48 evaluations on an approved balanced paired cohort."""
import argparse, csv, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
from paired_geometry import ROOT, sha, fingerprint, load_protocol, make_plan
from remaining_failures import run_command

EXPERIMENTS = ["exp1_white_quadrant", "exp2_white_center", "exp3_context_quadrant"]


# 按图像ID对齐三组预测，分别统计全样本、共同干净正确子集和配对差值。
def summarize(out, models, n=1000):
    summary = []
    paired = []
    for source in models:
        for target in models:
            predictions = []
            # 外层条件×四源模型共12次攻击，每次在四目标上评测，共48项。
            for exp in EXPERIMENTS:
                folder = out / "attacks" / exp / source
                with (folder / "metrics" / (target + ".csv")).open() as f:
                    rows = list(csv.DictReader(f))
                rows = sorted(rows, key=lambda x: x["filename"])
                predictions.append(rows)
            names = [[r["filename"] for r in rows] for rows in predictions]
            if (
                not names[0] == names[1] == names[2]
                or len(names[0]) != n
                or len(set(names[0])) != n
            ):
                raise ValueError("Unpaired prediction rows")
            # 共同干净正确集合取三组交集，排除不同背景造成的基线准确率差异。
            clean = np.array(
                [[int(r["clean_pred"]) == int(r["label"]) for r in rows] for rows in predictions]
            )
            common = clean.all(0)
            error = np.array(
                [[int(r["adv_pred"]) != int(r["label"]) for r in rows] for rows in predictions]
            )
            for i, exp in enumerate(EXPERIMENTS):
                folder = out / "attacks" / exp / source
                metric = json.loads((folder / "metrics" / (target + ".json")).read_text())
                summary.append(
                    dict(
                        experiment=exp,
                        source=source,
                        target=target,
                        white_box=source == target,
                        n=n,
                        clean_accuracy=metric["clean_accuracy"],
                        asr_all=metric["asr_all"],
                        n_clean_correct=metric["n_clean_correct"],
                        asr_clean_correct=metric["asr_clean_correct"],
                        n_common_clean_correct=int(common.sum()),
                        asr_common_clean_correct=(
                            float(error[i, common].mean()) if common.any() else None
                        ),
                        max_linf_uint8=metric["max_linf_uint8"],
                    )
                )
            # 配对差值分别为实验2减实验1、实验3减实验1，单位换成百分点。
            for i in [1, 2]:
                paired.append(
                    dict(
                        source=source,
                        target=target,
                        comparison=EXPERIMENTS[i] + " minus exp1",
                        delta_asr_all_pp=100 * float((error[i].astype(float) - error[0]).mean()),
                        n_common_clean_correct=int(common.sum()),
                        delta_asr_common_clean_correct_pp=(
                            100 * float((error[i, common].astype(float) - error[0, common]).mean())
                            if common.any()
                            else None
                        ),
                    )
                )
    for name, rows in [("summary.csv", summary), ("paired_deltas.csv", paired)]:
        with (out / name).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (out / "matrices").mkdir(exist_ok=True)
    for exp in EXPERIMENTS:
        for metric in ["asr_all", "asr_common_clean_correct"]:
            with (out / "matrices" / (exp + "_" + metric + "_pct.csv")).open(
                "w", newline="", encoding="utf-8-sig"
            ) as f:
                w = csv.writer(f)
                w.writerow(["source/target", *models])
                for source in models:
                    values = [
                        next(
                            r[metric]
                            for r in summary
                            if r["experiment"] == exp
                            and r["source"] == source
                            and r["target"] == target
                        )
                        for target in models
                    ]
                    w.writerow([source, *[100 * v if v is not None else "" for v in values]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, choices=[100, 500, 1000], default=1000)
    p.add_argument("--data")
    p.add_argument("--output")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    cfg = load_protocol(a.count)
    n = cfg["n"]
    models = cfg["source_models"]
    attack = cfg["attack"]
    data = Path(a.data or ROOT / ("assets/paired_bsr_%d" % n)).resolve()
    out = Path(a.output or ROOT / ("runs/paired_bsr_%d" % n)).resolve()
    print(
        json.dumps(
            dict(
                experiments=EXPERIMENTS,
                n_per_experiment=n,
                source_models=models,
                target_models=models,
                method="BSR",
                attack_groups=12,
                evaluations=48,
                attack=attack,
            ),
            indent=2,
        ),
        flush=True,
    )
    # 默认只打印计划。必须显式--execute，并通过审核和进程互斥检查后才启动GPU。
    if not a.execute:
        return
    if sys.platform != "linux" or not os.environ.get("CONDA_PREFIX"):
        raise SystemExit("Run in Linux bsr-tf25 environment")
    import fcntl

    (ROOT / "runs").mkdir(exist_ok=True)
    lock = (ROOT / "runs/.remaining.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another experimental suite is running; finish it first")
    from resume_core_suite import active_jobs

    if active_jobs():
        raise SystemExit("Existing attack/evaluation processes detected; finish them first")
    os.environ["LD_LIBRARY_PATH"] = (
        os.environ["CONDA_PREFIX"]
        + "/lib"
        + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else "")
    )
    # 核对审核时冻结的图像哈希，防止审核后换图或把1000张目录误用为100张。
    approval = json.loads((data / "APPROVED.json").read_text())
    if sha(data / "plan.json") != approval["plan_sha256"]:
        raise ValueError("Plan changed after review")
    if json.loads((data / "plan.json").read_text()) != dict(protocol=cfg, rows=make_plan(cfg)):
        raise ValueError("Data plan does not match --count and protocol")
    for row in approval["files"]:
        if sha(data / row["path"]) != row["sha256"]:
            raise ValueError("Approved file changed: " + row["path"])
    for exp in EXPERIMENTS:
        with (data / exp / "val_rs.csv").open() as f:
            rows = list(csv.DictReader(f))
        if (
            len(rows) != n
            or len({r["filename"] for r in rows}) != n
            or {r["filename"] for r in rows}
            != {p.name for p in (data / exp / "val_rs").glob("*.png")}
        ):
            raise ValueError("Expected exactly %d inputs" % n)
    protocol = dict(
        config=cfg,
        approval_sha256=sha(data / "APPROVED.json"),
        code={
            n: sha(ROOT / "scripts" / n)
            for n in ["attack_table12.py", "evaluate.py", "evaluate_all.py", "run_paired_bsr.py"]
        },
    )
    out.mkdir(parents=True, exist_ok=True)
    statefile = out / "state.json"
    state = (
        json.loads(statefile.read_text())
        if statefile.exists()
        else dict(protocol=fingerprint(protocol), jobs={})
    )
    if state["protocol"] != fingerprint(protocol):
        raise ValueError("Protocol or data changed; choose new --output")
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    (out / "data_approval.json").write_bytes((data / "APPROVED.json").read_bytes())

    def save():
        temp = statefile.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(statefile)

    def call(command):
        (out / "logs").mkdir(exist_ok=True)
        with (out / "commands.jsonl").open("a") as f:
            f.write(json.dumps(list(map(str, command))) + "\n")
        run_command(command, ROOT, out / "logs" / (str(time.time_ns()) + ".log"))

    for exp in EXPERIMENTS:
        for source in models:
            key = exp + "/" + source
            folder = out / "attacks" / exp / source
            valid = (folder / "COMPLETE").exists() and len(
                list((folder / "adversarial").glob("*.png"))
            ) == n
            for model in models:
                try:
                    m = json.loads((folder / "metrics" / (model + ".json")).read_text())
                    valid = (
                        valid
                        and m["n"] == n
                        and m["max_linf_uint8"] <= 16
                        and (folder / "metrics" / (model + ".csv")).exists()
                    )
                except (OSError, ValueError, KeyError):
                    valid = False
            if valid:
                print("Reused", key, flush=True)
                continue
            if folder.exists():
                backup = folder.with_name(folder.name + "_incomplete_" + str(time.time_ns()))
                folder.rename(backup)
            state["jobs"][key] = dict(status="running", run=str(folder))
            save()
            cmd = [
                sys.executable,
                ROOT / "scripts/attack_table12.py",
                "--method",
                "BSR",
                "--source",
                source,
                "--data",
                data / exp,
                "--output",
                folder,
            ]
            for name in [
                "batch",
                "copies",
                "iterations",
                "gradient_chunk",
                "zero_gradient_policy",
                "seed",
            ]:
                cmd += ["--" + name.replace("_", "-"), str(attack[name])]
            call(cmd)
            call(
                [
                    sys.executable,
                    ROOT / "scripts/evaluate_all.py",
                    "--run",
                    folder,
                    "--data",
                    data / exp,
                    "--batch",
                    "5",
                    "--models",
                    *models,
                ]
            )
            (folder / "COMPLETE").touch()
            state["jobs"][key]["status"] = "complete"
            save()
        sample = out / "samples" / exp
        if not (sample / "manifest.json").exists():
            if sample.exists():
                sample.rename(sample.with_name(sample.name + "_incomplete_" + str(time.time_ns())))
            call(
                [
                    sys.executable,
                    ROOT / "scripts/samples.py",
                    "--data",
                    data / exp,
                    "--out",
                    sample,
                    "--count",
                    "8",
                    "--blocks",
                    "2",
                    "--angle",
                    ".2",
                    "--seed",
                    "0",
                ]
            )
    summarize(out, models, n)
    (out / "COMPLETE").touch()
    print("PAIRED_BSR_%d_COMPLETE" % n, out, flush=True)


if __name__ == "__main__":
    main()
