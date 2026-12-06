# 中文阅读说明：单项防御评测总入口
# 输入/输出：先建立干净与对抗配对输入，再调用对应TF或Torch实现并汇总。
# 核对重点：报告弃权及条件ASR，不把只有部分防御的结果算作完整八防御平均。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""One command for clean+adversarial defense evaluation across separate environments."""
import argparse, csv, json, os, shutil, subprocess, sys, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--defense",
        required=True,
        choices=["HGD", "R&P", "NIPS-r3", "Bit-RD", "JPEG", "FD", "RS", "NRP"],
    )
    p.add_argument("--input", required=True)
    p.add_argument("--clean-dir", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model")
    p.add_argument("--bits", type=int)
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--noise-batch", type=int, default=32)
    p.add_argument("--repetitions", type=int, default=30)
    p.add_argument("--tf-python")
    p.add_argument("--torch-python")
    p.add_argument("--fd-border", choices=["edge304"])
    p.add_argument("--clean-cache")
    a = p.parse_args()
    if a.defense == "FD" and a.fd_border != "edge304":
        raise SystemExit(
            "FD requires explicit --fd-border edge304; user-authorized recipe, not confirmed paper border handling"
        )
    if a.defense in ["NRP", "JPEG", "Bit-RD", "FD"] and not a.model:
        raise SystemExit(
            "--model required: choose and record a classifier; BSR did not disclose this mapping"
        )
    if a.defense == "Bit-RD" and not a.bits:
        raise SystemExit("--bits required: BSR did not disclose bit depth")
    out = Path(a.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    inp = Path(a.input).resolve()
    clean = Path(a.clean_dir).resolve()
    labels = Path(a.labels).resolve()
    files = sorted(inp.glob("*.png"))
    assert files

    def link_or_copy(src, dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        return dst

    f2l = {r["filename"]: int(r["label"]) for r in csv.DictReader(labels.open())}
    selected = out / "clean_selected"
    selected.mkdir()
    for file in files:
        assert file.name in f2l and (clean / file.name).exists()
        link_or_copy(clean / file.name, selected / file.name)
    with (out / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "label"])
        w.writerows((file.name, f2l[file.name]) for file in files)
    labels = out / "labels.csv"
    shutil.copy2(labels, out / "val_rs.csv")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "upstream") + os.pathsep + env.get("PYTHONPATH", "")
    shutil.copytree(ROOT / "runtime/defenses", out / "runtime_snapshot")
    for name in ["vendor_sources.json", "defense_assets.json"]:
        shutil.copy2(ROOT / "configs" / name, out / name)

    def run(kind, args):
        exe = a.tf_python if kind == "tf" else a.torch_python
        prefix = (
            [str(Path(exe).resolve())]
            if exe
            else [
                "conda",
                "run",
                "--no-capture-output",
                "-n",
                "bsr-tf25" if kind == "tf" else "bsr-defenses",
                "python",
            ]
        )
        with (out / "commands.log").open("a") as log:
            log.write(json.dumps(prefix + list(map(str, args))) + "\n")
            log.flush()
            subprocess.run(
                prefix + list(map(str, args)),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    (out / "config.json").write_text(
        json.dumps(
            dict(
                vars(a),
                table4_equivalent=False,
                reason="Author defense deployed; exact BSR defense variant/classifier and ensemble attack recipe not fully disclosed",
            ),
            indent=2,
        )
    )
    cache = None
    if a.clean_cache:
        identity = dict(
            defense=a.defense,
            model=a.model,
            bits=a.bits,
            dynamic=a.dynamic,
            samples=a.samples,
            repetitions=a.repetitions,
            fd_border=a.fd_border,
            device=a.device,
            clean_dir=str(clean),
            labels=hashlib.sha256(labels.read_bytes()).hexdigest(),
            code=hashlib.sha256(
                (ROOT / "scripts/defense_tf.py").read_bytes()
                + (ROOT / "scripts/defense_torch.py").read_bytes()
            ).hexdigest(),
        )
        cache = (
            Path(a.clean_cache).resolve()
            / hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        )
    for tag, folder in [("clean", selected), ("adv", inp)]:
        target = out / tag
        if tag == "clean" and cache is not None and (cache / "CACHE_COMPLETE").is_file():
            shutil.copytree(cache, target, copy_function=link_or_copy)
            continue
        if a.defense in ["HGD", "RS", "NRP"]:
            args = [
                ROOT / "scripts/defense_torch.py",
                "--defense",
                a.defense,
                "--input",
                folder,
                "--labels",
                labels,
                "--output",
                target,
                "--device",
                a.device,
                "--samples",
                a.samples,
                "--noise-batch",
                a.noise_batch,
            ]
            if a.dynamic:
                args += ["--dynamic"]
            run("torch", args)
        elif a.defense == "NIPS-r3":
            target.mkdir()
            run(
                "tf",
                [
                    ROOT / "runtime/defenses/nips_r3/defense_mmd.py",
                    "--input_dir=" + str(folder),
                    "--checkpoint_path=" + str(ROOT / "assets/defenses/nips_r3"),
                    "--output_file=" + str(target / "predictions.csv"),
                ],
            )
        else:
            args = [
                ROOT / "scripts/defense_tf.py",
                "--defense",
                a.defense,
                "--input",
                folder,
                "--labels",
                labels,
                "--output",
                target,
                "--repetitions",
                a.repetitions,
            ]
            if a.model:
                args += ["--model", a.model]
            if a.bits:
                args += ["--bits", a.bits]
            if a.fd_border:
                args += ["--fd-border", a.fd_border]
            run("tf", args)
        if tag == "clean" and cache is not None and not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(target, cache, copy_function=link_or_copy)
            (cache / "CACHE_COMPLETE").touch()
    if a.defense == "NRP":
        modelrun = out / "classifier"
        modelrun.mkdir()
        shutil.copytree(out / "adv/images", modelrun / "adversarial")
        run(
            "tf",
            [
                ROOT / "scripts/evaluate.py",
                "--run",
                modelrun,
                "--data",
                out,
                "--model",
                a.model,
                "--defended",
                "--clean-dir",
                out / "clean/images",
            ],
        )
        metric = json.loads((modelrun / "metrics" / (a.model + ".json")).read_text())
        metric["table4_equivalent"] = False
        (out / "metrics.json").write_text(json.dumps(metric, indent=2))
        shutil.copy2(modelrun / "metrics" / (a.model + ".csv"), out / "paired_predictions.csv")
        # evaluate.py expects val_rs.csv next to the label manifest.
        (out / "COMPLETE").touch()
        return

    def read(path):
        with path.open() as f:
            rows = list(csv.reader(f))
        if rows and rows[0][0] == "filename":
            header = rows.pop(0)
            idx = header.index("prediction")
            return {r[0]: int(r[idx]) for r in rows}
        return {r[0]: int(r[1]) for r in rows}

    cp = read(out / "clean/predictions.csv")
    ap = read(out / "adv/predictions.csv")
    names = {f.name for f in files}
    assert set(cp) == set(ap) == names
    rows = [
        dict(
            filename=n,
            label=f2l[n],
            clean_prediction=cp[n],
            adv_prediction=ap[n],
            clean_abstained=cp[n] == -1,
            adv_abstained=ap[n] == -1,
        )
        for n in sorted(names)
    ]
    correct = [r for r in rows if r["clean_prediction"] == r["label"]]
    with (out / "paired_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    metrics = dict(
        n=len(rows),
        clean_accuracy=sum(r["clean_prediction"] == r["label"] for r in rows) / len(rows),
        asr_including_abstention=sum(r["adv_prediction"] != r["label"] for r in rows) / len(rows),
        asr_clean_correct=(
            sum(r["adv_prediction"] != r["label"] for r in correct) / len(correct)
            if correct
            else None
        ),
        adv_abstention_rate=sum(r["adv_abstained"] for r in rows) / len(rows),
        table4_equivalent=False,
    )
    accepted = [r for r in rows if not r["adv_abstained"]]
    metrics["asr_given_nonabstention"] = (
        sum(r["adv_prediction"] != r["label"] for r in accepted) / len(accepted)
        if accepted
        else None
    )
    metrics["wrong_nonabstaining_fraction_all"] = sum(
        r["adv_prediction"] != r["label"] and not r["adv_abstained"] for r in rows
    ) / len(rows)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "COMPLETE").touch()
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
