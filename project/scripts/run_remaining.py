# 中文阅读说明：论文剩余表格的调度与恢复
# 输入/输出：默认只打印计划；--execute才执行，按协议哈希管理状态和结果。
# 核对重点：PAM保留缺失，OOM与完整成功区分记录，组合采用用户授权补充协议。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Plan (default) or execute remaining tables and new adaptive-cut experiments.

Never labels the user-authorized missing settings as confirmed author settings.
"""
import argparse, csv, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
from remaining_failures import GpuOutOfMemory, run_command

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["inception_v3", "inception_v4", "inception_resnet_v2", "resnet_v2"]
COMBINED = [
    "BSR-DIM",
    "BSR-TIM",
    "BSR-SIM",
    "BSR-Admix",
    "Admix-TI-DIM",
    "BSR-TI-DIM",
    "BSR-SI-TI-DIM",
]
ENSEMBLE = ["DIM", "TIM", "SIM", "Admix", "BSR", "Admix-TI-DIM", "BSR-TI-DIM", "BSR-SI-TI-DIM"]
DEFENSE_ATTACKS = ["Admix-TI-DIM", "BSR-TI-DIM", "BSR-SI-TI-DIM"]
DEFENSES = ["HGD", "R&P", "NIPS-r3", "Bit-RD", "JPEG", "FD", "RS", "NRP"]


def jobs(table, sources, seeds, policies=None):
    policies = policies or [
        "random",
        "random_control",
        "subject",
        "features",
        "hybrid_control",
        "hybrid",
    ]
    result = []
    for t, source in [
        ("2", "inception_v3"),
        ("5", "inception_v4"),
        ("6", "inception_resnet_v2"),
        ("7", "resnet_v2"),
    ]:
        if table in ["all", t]:
            result.extend(
                dict(table=t, source=source, method=m, seed=0, policy="random") for m in COMBINED
            )
    if table in ["all", "3"]:
        result.extend(
            dict(table="3", source="ensemble", method=m, seed=0, policy="random") for m in ENSEMBLE
        )
    if table in ["all", "4"]:
        result.extend(
            dict(table="4", source="ensemble", method=m, seed=0, policy="random", defenses=DEFENSES)
            for m in DEFENSE_ATTACKS
        )
    if table == "adaptive":
        result.extend(
            dict(table="adaptive", source=s, method="BSR", seed=seed, policy=policy)
            for s in sources
            for seed in seeds
            for policy in policies
        )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--table", choices=["2", "3", "4", "5", "6", "7", "all", "adaptive"], required=True
    )
    p.add_argument("--phase", choices=["smoke", "full"], default="full")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--output")
    p.add_argument("--sources", nargs="+", choices=SOURCES, default=["inception_v3"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--gradient-chunk", type=int, default=8)
    p.add_argument("--copies", type=int, default=20)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--tf-python", default=sys.executable)
    p.add_argument("--torch-python")
    p.add_argument("--device", default="cuda")
    p.add_argument("--part-boxes")
    p.add_argument(
        "--policies",
        nargs="+",
        choices=[
            "random",
            "random_control",
            "subject",
            "features",
            "feature_spread",
            "hybrid",
            "hybrid_control",
        ],
        default=["random", "random_control", "subject", "features", "hybrid_control", "hybrid"],
    )
    p.add_argument("--continue-on-oom", action="store_true")
    p.add_argument("--skip-attack", action="append", default=[], metavar="SOURCE/METHOD")
    a = p.parse_args()
    matrix = jobs(a.table, a.sources, a.seeds, a.policies)
    blocked = (
        []
        if a.table == "adaptive"
        else [
            "PAM / BSR-PAM / PAM-TI-DIM: original 3-path predictor and weights unavailable; no substitute generated"
        ]
    )
    known = {
        (j["source"] + "/" + j["method"])
        for j in jobs("all", a.sources, a.seeds) + jobs("adaptive", a.sources, a.seeds, a.policies)
    }
    if set(a.skip_attack) - known:
        raise SystemExit("Unknown --skip-attack: " + str(set(a.skip_attack) - known))
    print(
        json.dumps(
            dict(
                jobs=matrix,
                blocked=blocked,
                skip_attack=a.skip_attack,
                continue_on_oom=a.continue_on_oom,
                recipe="user-authorized name order",
                paper_exact=False,
            ),
            indent=2,
        )
    )
    if not a.execute:
        return
    if sys.platform == "linux" and os.environ.get("CONDA_PREFIX"):
        library = str(Path(a.tf_python).resolve().parent.parent / "lib")
        os.environ["LD_LIBRARY_PATH"] = library + (
            ":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""
        )
    if sys.platform == "linux":
        import fcntl

        (ROOT / "runs").mkdir(exist_ok=True)
        lock = (ROOT / "runs/.remaining.lock").open("w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another remaining-table runner is active")
        from resume_core_suite import active_jobs

        active = active_jobs()
        if active:
            raise SystemExit(
                "Existing experiment processes found; finish them before starting this suite: "
                + str(active)
            )
    if a.gradient_chunk < 0 or a.copies < 1 or a.iterations < 1:
        raise ValueError("Invalid attack parameters")
    data = ROOT / ("assets/dev_data" if a.phase == "full" else "assets/remaining_smoke40")
    if a.phase == "smoke":
        subprocess.run(
            [
                a.tf_python,
                str(ROOT / "scripts/assets.py"),
                "--subset",
                "40",
                "--smoke-dir",
                "assets/remaining_smoke40",
            ],
            check=True,
        )
    expected_n = 1000 if a.phase == "full" else 40
    with (data / "val_rs.csv").open() as stream:
        data_rows = list(csv.DictReader(stream))
    if len(data_rows) != expected_n:
        raise SystemExit("Unexpected image count for selected phase")
    if a.table in ["all", "4"]:
        for folder in ["hgd", "nips_r3", "nrp", "rs"]:
            if not (ROOT / "assets/defenses" / folder).is_dir():
                raise SystemExit(
                    "Upload BSR_defense_assets.zip and run setup_defenses.sh before Table4; missing "
                    + folder
                )
        required = [
            "hgd/denoise_incepv3_012.ckpt",
            "hgd/denoise_inres_014.ckpt",
            "hgd/denoise_res_015.ckpt",
            "hgd/denoise_rex_001.ckpt",
            "nrp/NRP.pth",
            "rs/checkpoint_sigma0.50.pth.tar",
        ]
        for file in required:
            if not (ROOT / "assets/defenses" / file).is_file():
                raise SystemExit("Missing defense checkpoint " + file)
    out = (
        Path(a.output).resolve()
        if a.output
        else ROOT
        / "runs"
        / (("adaptive_" if a.table == "adaptive" else "remaining_") + a.phase + "_v3")
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "attacks").mkdir(exist_ok=True)
    (out / "tables").mkdir(exist_ok=True)
    proto = dict(
        data=str(data),
        phase=a.phase,
        gradient_chunk=a.gradient_chunk,
        copies=a.copies,
        iterations=a.iterations,
        ti="VJP marker at named position",
        ensemble="mean CE",
        zero_gradient_policy="zero",
        part_boxes=a.part_boxes,
    )
    proto["code_sha256"] = hashlib.sha256(
        b"".join(
            (ROOT / "scripts" / name).read_bytes()
            for name in [
                "attack_extended.py",
                "adaptive_geometry.py",
                "defense_tf.py",
                "run_defense.py",
                "defense_torch.py",
            ]
        )
    ).hexdigest()
    if a.part_boxes:
        proto["part_boxes_sha256"] = hashlib.sha256(Path(a.part_boxes).read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(proto, sort_keys=True).encode()).hexdigest()
    # 协议哈希包含代码内容；即便只加注释也会变更哈希，旧未完成任务宜继续用原版本。
    statefile = out / "state.json"
    state = (
        json.loads(statefile.read_text())
        if statefile.exists()
        else dict(protocol_sha256=digest, protocol=proto, attacks={}, defenses={})
    )
    if state["protocol_sha256"] != digest:
        raise SystemExit(
            "Protocol differs from previous run. Choose a new --output; existing results retained."
        )

    def save():
        temporary = statefile.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(statefile)

    def call(command):
        with (out / "commands.jsonl").open("a") as stream:
            stream.write(json.dumps([str(v) for v in command]) + "\n")
        logs = out / "task_logs"
        logs.mkdir(exist_ok=True)
        run_command(command, ROOT, logs / (str(time.time_ns()) + "_" + str(os.getpid()) + ".log"))

    samples = 1000 if a.phase == "full" else 16
    collected = []

    # 同时检查完成标记、图像数量与指标，避免复用半完成任务。
    def complete_attack(folder):
        try:
            if (
                not (folder / "COMPLETE").is_file()
                or len(list((folder / "adversarial").glob("*.png"))) != expected_n
            ):
                return False
            if json.loads((folder / "config.json").read_text())["n"] != expected_n:
                return False
            metrics = list((folder / "metrics").glob("*.json"))
            return len(metrics) == 7 and all(
                json.loads(f.read_text())["n"] == expected_n
                and json.loads(f.read_text())["max_linf_uint8"] <= 16
                for f in metrics
            )
        except (OSError, ValueError, KeyError):
            return False

    gaps = []

    # 把缺失方法及原因写入skipped文件，保持部分完成的状态可见。
    def gap(kind, key, reason):
        gaps.append(dict(kind=kind, key=key, reason=reason))
        (out / ("skipped_" + a.table + ".json")).write_text(json.dumps(gaps, indent=2))
        print("SKIPPED", kind, key, reason, flush=True)

    # 符合当前协议的完整结果可复用，否则创建新运行并记录状态。
    def ensure_attack(job, key):
        previous = state["attacks"].get(key, {})
        run = Path(previous.get("run", "missing"))
        if previous.get("status") != "complete" or not complete_attack(run):
            run = (
                out
                / "attacks"
                / (
                    key
                    + "_"
                    + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
                    + "_"
                    + str(os.getpid())
                )
            )
            state["attacks"][key] = dict(status="running", run=str(run), job=job)
            save()
            cmd = [
                a.tf_python,
                ROOT / "scripts/attack_extended.py",
                "--source",
                job["source"],
                "--method",
                job["method"],
                "--data",
                data,
                "--output",
                run,
                "--seed",
                job["seed"],
                "--copies",
                a.copies,
                "--iterations",
                a.iterations,
                "--gradient-chunk",
                a.gradient_chunk,
                "--cut-policy",
                job["policy"],
                "--zero-gradient-policy",
                "zero",
            ]
            if job["policy"] != "random":
                source = "inception_v3" if job["source"] == "ensemble" else job["source"]
                cache = ROOT / "assets" / ("attention_" + a.phase) / source
                if not (cache / "COMPLETE").is_file():
                    if cache.exists():
                        raise SystemExit(
                            "Incomplete attention cache: "
                            + str(cache)
                            + "; preserve or rename it before rebuilding"
                        )
                    call(
                        [
                            a.tf_python,
                            ROOT / "scripts/build_attention_cache.py",
                            "--source",
                            source,
                            "--data",
                            data,
                            "--output",
                            cache,
                        ]
                    )
                cmd += ["--attention-cache", cache]
                if a.part_boxes and job["policy"] in [
                    "features",
                    "feature_spread",
                    "hybrid",
                    "hybrid_control",
                ]:
                    cmd += ["--part-boxes", Path(a.part_boxes).resolve()]
            call(cmd)
            call(
                [
                    a.tf_python,
                    ROOT / "scripts/evaluate_all.py",
                    "--run",
                    run,
                    "--data",
                    data,
                    "--batch",
                    "5",
                ]
            )
            call(
                [
                    a.tf_python,
                    ROOT / "scripts/render_adaptive_samples.py",
                    "--run",
                    run,
                    "--data",
                    data,
                ]
            )
            (run / "COMPLETE").touch()
            state["attacks"][key]["status"] = "complete"
            save()
        return run

    for job in matrix:
        key = "%s_%s_%s_seed%d" % (job["source"], job["method"], job["policy"], job["seed"])
        previous = state["attacks"].get(key, {})
        verified = previous.get("status") == "complete" and complete_attack(
            Path(previous.get("run", "missing"))
        )
        if not verified and job["source"] + "/" + job["method"] in a.skip_attack:
            state["attacks"][key] = dict(
                previous, status="skipped_by_user", job=job, reason="explicit --skip-attack"
            )
            save()
            gap("attack", key, "explicit --skip-attack; dependent defenses also unavailable")
            continue
        if not verified and a.continue_on_oom and previous.get("status") == "failed_oom":
            gap("attack", key, "previous GPU OOM; dependent defenses also unavailable")
            continue
        try:
            run = ensure_attack(job, key)
        # 只有明确OOM且开启continue-on-oom才跳过，缺口会写入状态而不是填充结果。
        except GpuOutOfMemory as error:
            state["attacks"][key].update(status="failed_oom", reason=str(error))
            save()
            if not a.continue_on_oom:
                raise
            gap("attack", key, "GPU OOM; dependent defenses also unavailable")
            continue
        if "defenses" not in job:
            for f in sorted((run / "metrics").glob("*.json")):
                m = json.loads(f.read_text())
                if job["table"] in ["2", "5", "6", "7"] and m["model"] == job["source"]:
                    continue
                record = dict(
                    table=job["table"],
                    source=job["source"],
                    method=job["method"],
                    policy=job["policy"],
                    seed=job["seed"],
                    target=m["model"],
                    n=m["n"],
                    asr_pct=100 * m["asr_all"],
                    clean_accuracy_pct=100 * m["clean_accuracy"],
                    paper_exact=False,
                    run=str(run),
                )
                if job["table"] == "adaptive":
                    excluded = set(
                        json.loads((ROOT / "configs/cat_landmarks.json").read_text())["points_xy"]
                    )
                    with f.with_suffix(".csv").open() as stream:
                        heldout = [
                            v for v in csv.DictReader(stream) if v["filename"] not in excluded
                        ]
                    record["holdout_n"] = len(heldout)
                    record["holdout_asr_pct"] = (
                        100
                        * sum(int(v["adv_pred"]) != int(v["label"]) for v in heldout)
                        / len(heldout)
                        if heldout
                        else None
                    )
                collected.append(record)
        else:
            defense_rows = []
            for defense in job["defenses"]:
                defensekey = key + "_" + defense
                previous = state["defenses"].get(defensekey, {})
                dest = Path(previous.get("run", "missing"))
                if previous.get("status") != "complete" or not (dest / "COMPLETE").is_file():
                    dest = run / (
                        "defense_" + defense.replace("&", "and") + "_" + str(int(time.time()))
                    )
                    state["defenses"][defensekey] = dict(status="running", run=str(dest))
                    save()
                    cmd = [
                        sys.executable,
                        ROOT / "scripts/run_defense.py",
                        "--defense",
                        defense,
                        "--input",
                        run / "adversarial",
                        "--clean-dir",
                        data / "val_rs",
                        "--labels",
                        data / "val_rs.csv",
                        "--output",
                        dest,
                        "--tf-python",
                        a.tf_python,
                        "--device",
                        a.device,
                        "--samples",
                        samples,
                        "--noise-batch",
                        "32",
                        "--repetitions",
                        "30",
                        "--clean-cache",
                        out / "clean_cache" / defense,
                    ]
                    if a.torch_python:
                        cmd += ["--torch-python", a.torch_python]
                    if defense in ["JPEG", "Bit-RD", "FD", "NRP"]:
                        cmd += ["--model", "inception_v3"]
                    if defense == "Bit-RD":
                        cmd += ["--bits", "4"]
                    if defense == "FD":
                        cmd += ["--fd-border", "edge304"]
                    if a.continue_on_oom and previous.get("status") == "failed_oom":
                        state["defenses"][defensekey] = previous
                        save()
                        gap("defense", defensekey, "previous GPU OOM")
                        continue
                    try:
                        call(cmd)
                    except GpuOutOfMemory as error:
                        state["defenses"][defensekey].update(status="failed_oom", reason=str(error))
                        save()
                        if not a.continue_on_oom:
                            raise
                        gap("defense", defensekey, "GPU OOM")
                        continue
                    state["defenses"][defensekey]["status"] = "complete"
                    save()
                m = json.loads((dest / "metrics.json").read_text())
                asr = m.get("asr_including_abstention", m.get("asr_all"))
                defense_rows.append(
                    dict(
                        table="4",
                        source="ensemble",
                        method=job["method"],
                        policy="random",
                        seed=0,
                        target=defense,
                        n=m["n"],
                        asr_pct=100 * asr,
                        clean_accuracy_pct=100 * m["clean_accuracy"],
                        paper_exact=False,
                        run=str(dest),
                    )
                )
            collected.extend(defense_rows)
            if len(defense_rows) == len(DEFENSES):
                subset = defense_rows
                collected.append(
                    dict(
                        table="4",
                        source="ensemble",
                        method=job["method"],
                        policy="random",
                        seed=0,
                        target="Average",
                        n=subset[0]["n"],
                        asr_pct=sum(v["asr_pct"] for v in subset) / len(subset),
                        clean_accuracy_pct=sum(v["clean_accuracy_pct"] for v in subset)
                        / len(subset),
                        paper_exact=False,
                        run=str(run),
                    )
                )
        if collected:
            # Incremental export survives a later method failing.
            target = out / "tables" / ("table_" + a.table + ".csv")
            with target.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(collected[0]))
                writer.writeheader()
                writer.writerows(collected)
    if not collected:
        with (out / "tables" / ("table_" + a.table + ".csv")).open(
            "w", newline="", encoding="utf-8-sig"
        ) as stream:
            csv.writer(stream).writerow(
                [
                    "table",
                    "source",
                    "method",
                    "policy",
                    "seed",
                    "target",
                    "n",
                    "asr_pct",
                    "clean_accuracy_pct",
                    "paper_exact",
                    "run",
                ]
            )
    if a.table == "adaptive":
        import statistics

        groups = {}
        for row in collected:
            if row["target"] == row["source"]:
                continue
            key = (row["source"], row["policy"], row["seed"])
            groups.setdefault(key, []).append(
                row["holdout_asr_pct"] if row["holdout_asr_pct"] is not None else row["asr_pct"]
            )
        per_seed = {key: sum(values) / len(values) for key, values in groups.items()}
        summary = []
        for source in a.sources:
            for policy in a.policies:
                values = [v for (s, p, seed), v in per_seed.items() if s == source and p == policy]
                summary.append(
                    dict(
                        source=source,
                        policy=policy,
                        seeds=len(values),
                        evaluation_set="exclude five development cat images",
                        mean_transfer_asr_pct=statistics.mean(values),
                        std_over_seeds_pct=statistics.stdev(values) if len(values) > 1 else 0,
                    )
                )
        with (out / "tables/adaptive_summary.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    (out / ("skipped_" + a.table + ".json")).write_text(json.dumps(gaps, indent=2))
    report = dict(
        table=a.table,
        phase=a.phase,
        status="finished_with_gaps" if gaps else "complete_available_rows",
        gaps=gaps,
        known_unavailable=blocked,
        skip_attack=a.skip_attack,
        continue_on_oom=a.continue_on_oom,
        summary_csv=str(out / "tables" / ("table_" + a.table + ".csv")),
    )
    (out / ("status_" + a.table + ".json")).write_text(json.dumps(report, indent=2))
    # 完成全部可用任务与带缺口结束使用不同标记，PAM缺失还需看known_unavailable。
    full_marker = out / ("COMPLETE_" + a.table)
    partial_marker = out / ("FINISHED_WITH_GAPS_" + a.table)
    obsolete = full_marker if gaps else partial_marker
    if obsolete.exists():
        obsolete.unlink()
    (partial_marker if gaps else full_marker).touch()
    save()
    print(
        "Selected experiments finished WITH GAPS:" if gaps else "Selected experiments completed:",
        out,
        flush=True,
    )


if __name__ == "__main__":
    main()
