# 中文阅读说明：逐图复算与论文对照
# 输入/输出：读取运行目录、预测CSV和指标JSON，按样本身份与配置匹配论文单元格。
# 核对重点：完整千图、缩短诊断、PAM缺失和未测结果必须分别记录。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Compare saved paired predictions with their metrics and the published ASR tables."""
import argparse
import csv
import hashlib
import json
import math
import os
import posixpath
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ERRORS = (OSError, ValueError, TypeError, KeyError, csv.Error)
# Frozen from the project's 1000-image dev_data/val_rs.csv, independent of CSV row order.
COHORT_SHA256 = "8ec0ea489db15a6f785c17d48969a19400bac6343e3dfd3750ad298e11cf14d8"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def labels_by_name(rows):
    labels = {r["filename"]: int(r["label"]) for r in rows}
    if not labels or "" in labels or len(labels) != len(rows):
        raise ValueError("Missing or duplicate image identifier")
    if any(label < 1 or label > 1000 for label in labels.values()):
        raise ValueError("Label outside 1..1000")
    return labels


def cohort_digest(manifest):
    pairs = "".join("%s\t%d\n" % item for item in sorted(manifest.items()))
    return hashlib.sha256(pairs.encode("utf-8")).hexdigest()


def rate(count, total):
    return count / total if total else None


# 从逐图预测重新计数分子与分母，并与记录的汇总指标交叉核对。
def audit_pair(metric_file, csv_file, manifest, defense):
    metric = read_json(metric_file)
    rows = read_csv(csv_file)
    labels = labels_by_name(rows)
    n = len(rows)
    clean_correct = affected = lost = abstained = 0
    norm_max = None
    for row in rows:
        label = labels[row["filename"]]
        clean = int(row.get("clean_pred", row.get("clean_prediction")))
        adv = int(row.get("adv_pred", row.get("adv_prediction")))
        if not all((-1 if defense else 0) <= x <= 1000 for x in (clean, adv)):
            raise ValueError("Prediction outside supported class indices")
        for col, pred in (("clean_abstained", clean), ("adv_abstained", adv)):
            if col in row and row[col].lower() != str(pred == -1).lower():
                raise ValueError("Inconsistent abstention flag: " + col)
        clean_correct += clean == label
        affected += adv != label
        lost += clean == label and adv != label
        abstained += adv == -1
        if "linf_uint8" in row:
            value = float(row["linf_uint8"])
            if not math.isfinite(value) or not 0 <= value <= 255:
                raise ValueError("Invalid pixel norm")
            norm_max = max(norm_max or 0, value)
    if not defense and (norm_max is None or norm_max > 16):
        raise ValueError("Missing or out-of-bound reported input norm")
    primary = "asr_including_abstention" if "asr_including_abstention" in metric else "asr_all"
    expected = {
        "n": n,
        "clean_accuracy": clean_correct / n,
        primary: affected / n,
        "asr_clean_correct": rate(lost, clean_correct),
    }
    optional = {
        "n_clean_correct": clean_correct,
        "max_linf_uint8": norm_max,
        "adv_abstention_rate": abstained / n,
        "asr_given_nonabstention": rate(affected - abstained, n - abstained),
        "wrong_nonabstaining_fraction_all": (affected - abstained) / n,
    }
    expected.update((key, val) for key, val in optional.items() if key in metric)
    for key, val in expected.items():
        seen = metric[key]
        if seen is None and val is None:
            continue
        if (
            val is None
            or not isinstance(seen, (float, int))
            or not math.isclose(val, seen, abs_tol=1e-8)
        ):
            raise ValueError("JSON disagrees with paired predictions: " + key)
    return dict(
        n=n,
        canonical_cohort=labels == manifest,
        clean_correct=clean_correct,
        adv_wrong_including_abstentions=affected,
        adv_abstained=abstained,
        accepted=n - abstained,
        wrong_among_accepted=affected - abstained,
        lost_among_clean_correct=lost,
        asr_pct=100 * affected / n,
        asr_clean_correct_pct=100 * lost / clean_correct if clean_correct else None,
        asr_accepted_pct=100 * (affected - abstained) / (n - abstained) if n != abstained else None,
        recorded_max_linf_uint8=norm_max,
    )


def config(run):
    cfg = read_json(run / "config.json") if (run / "config.json").is_file() else {}
    if (run / "config.txt").is_file():
        words = (run / "config.txt").read_text(encoding="utf-8-sig").split()
        cfg["_launcher"] = dict(w.split("=", 1) for w in words if "=" in w)
    return cfg


def matches(cfg, expected):
    return all(
        key in cfg and type(cfg[key]) is type(value) and cfg[key] == value
        for key, value in expected.items()
    )


def batch_size(method):
    if "Admix" in method:
        return 8
    return 5 if "BSR" in method else 10


def v2_full(cfg):
    method = cfg.get("method", "")
    expected = dict(
        paper_exact=False,
        n=1000,
        iterations=10,
        copies=20,
        epsilon_uint8=16,
        cut_policy="random",
        seed=0,
        batch=batch_size(method),
        gradient_chunk=8,
        momentum=1,
        di_probability=0.5,
        ti_kernel=7,
        zero_gradient_policy="zero",
        auxiliary_logits=False,
        recipe_origin="user authorized name-order protocol",
        ti_position="identity forward marker at named position; convolution in VJP",
        ensemble_fusion="mean per-model CE; label argmax of mean clean logits",
    )
    aliases = {"DIM": ["DI"], "TIM": ["TI"], "SIM": ["SI"], "Admix": ["Admix", "SI"]}
    expected["stages"] = [
        stage for token in method.split("-") for stage in aliases.get(token, [token])
    ]
    return "PAM" not in method and matches(cfg, expected)


def core_full(cfg):
    launch = cfg.get("_launcher", {})
    method = launch.get("method", "")
    ablation = method in ("MI", "BS", "BR") and launch.get("source") == "inception_v3"
    if not ablation and method not in ("BSR", "Admix", "DIM", "SIM", "TIM"):
        return False
    header = dict(
        phase="full",
        mode="official",
        label="prediction",
        seed="0",
        copies="1" if method == "MI" else "20",
        batch="5" if ablation else str(batch_size(method)),
        blocks="2",
        angle="0.2",
    )
    if not matches(launch, header) or launch.get("zero_gradient_policy", "error") not in (
        "error",
        "zero",
    ):
        return False
    fixed = {
        "iterations": "10",
        "num_iter": "10",
        "epsilon_uint8": "16",
        "max_epsilon": "16",
        "momentum": "1",
    }
    if any(key in launch and launch[key] != value for key, value in fixed.items()):
        return False
    if method == "BSR" or ablation:
        # This launcher fixes T, epsilon and momentum in run.sh and emits only config.txt.
        return set(cfg) == {"_launcher"}
    expected = dict(
        source=launch.get("source"),
        method=method,
        n=1000,
        batch=batch_size(method),
        iterations=10,
        epsilon_uint8=16,
        momentum=1,
        seed=0,
        label_mode="source_prediction",
        bsr_copies=20,
        bsr_blocks=2,
        bsr_angle_stddev_rad=0.2,
        di_probability=0.5,
        di_resize=331,
        ti_kernel=7,
        scale_copies=5,
        admix_images=3,
        admix_strength=0.2,
        protocol_status="published_components_with_BSR_paper_parameters",
    )
    # Older adapters predate both optional settings and used the unchunked/error behavior.
    return (
        matches(cfg, expected)
        and cfg.get("gradient_chunk", 0) == 0
        and cfg.get("zero_gradient_policy", "error") == launch.get("zero_gradient_policy", "error")
    )


def path_key(path):
    normalized = posixpath.normpath(str(path).replace("\\", "/"))
    if normalized.startswith("//") or (len(normalized) > 2 and normalized[1:3] == ":/"):
        return normalized.casefold()
    return normalized


def planned_defense(cfg, run, parent, sources):
    defense = cfg.get("defense")
    if defense not in ("Bit-RD", "FD", "NRP", "R&P", "RS", "JPEG", "HGD", "NIPS-r3"):
        return False
    if defense in ("JPEG", "FD", "Bit-RD", "NRP") and cfg.get("model") != "inception_v3":
        return False
    settings = {
        "Bit-RD": {"bits": 4},
        "FD": {"fd_border": "edge304"},
        "NRP": {"dynamic": False},
        "R&P": {"repetitions": 30},
        "RS": {"samples": 1000, "noise_batch": 32},
    }
    if not matches(cfg, settings.get(defense, {})):
        return False
    # NIPS-r3 writes prediction CSVs directly. Other workers save their effective options.
    if defense == "NIPS-r3":
        return True
    for side in ("clean", "adv"):
        worker_file = run / side / "config.json"
        if not worker_file.is_file():
            return False
        worker = read_json(worker_file)
        if side == "adv" and source_for_defense(worker, sources) != parent:
            return False
        effective = dict(settings.get(defense, {}), defense=defense)
        if defense == "RS":
            effective["alpha"] = 0.001
        if defense == "JPEG":
            effective["jpeg_quality"] = 75
        if defense in ("Bit-RD", "FD", "JPEG"):
            effective["model"] = "inception_v3"
        if not matches(worker, effective):
            return False
    return True


def protocol_group(cfg, run, defense, parent, sources):
    if not (run / "COMPLETE").is_file():
        return None
    if defense:
        if (
            parent
            and (parent / "COMPLETE").is_file()
            and planned_defense(cfg, run, parent, sources)
        ):
            source_cfg = config(parent)
            if v2_full(source_cfg) and source_cfg.get("source") == "ensemble":
                return "4", "ensemble", source_cfg["method"]
        return None
    source, method = cfg.get("source"), cfg.get("method")
    if "_launcher" in cfg:
        launch = cfg["_launcher"]
        table = "fig3" if launch.get("method") in ("MI", "BS", "BR") else "1"
        return (table, launch["source"], launch["method"]) if core_full(cfg) else None
    if v2_full(cfg):
        by_source = {
            "inception_v3": "2",
            "ensemble": "3",
            "inception_v4": "5",
            "inception_resnet_v2": "6",
            "resnet_v2": "7",
        }
        return by_source.get(source), source, method
    return None


def project_relative(path):
    parts = PurePosixPath(path).parts
    names = tuple(s.casefold() for s in parts)
    if ROOT.name.casefold() in names:
        start = len(parts) - tuple(reversed(names)).index(ROOT.name.casefold())
        return PurePosixPath(*parts[start:]).as_posix()
    return None


def is_absolute(path):
    return path.startswith("/") or (len(path) > 2 and path[1:3] == ":/")


def record_files(root, sources):
    # Skip the large images, activation caches, source snapshots and weight folders.
    for dirname, dirs, files in os.walk(root):
        run = Path(dirname)
        if "config.json" in files and (
            "adversarial" in dirs
            or "metrics" in dirs
            or "ATTACK_COMPLETE" in files
            or "COMPLETE" in files
        ):
            try:
                meta = read_json(run / "config.json")
                if meta.get("source") == "ensemble" and meta.get("output"):
                    for raw in (run, meta["output"]):
                        path = path_key(raw)
                        sources["path", path].add(run)
                        relative = project_relative(path)
                        if relative:
                            sources["relative", relative].add(run)
                        if not is_absolute(path):
                            sources["declared_relative", relative or path].add(run)
                            sources["declared_relative_windows", (relative or path).casefold()].add(
                                run
                            )
            except ERRORS:
                pass  # A malformed config is reported when its metrics are read.
        paired = "paired_predictions.csv" in files or (
            "metrics.json" in files and "clean" in dirs and "adv" in dirs
        )
        if paired and ("config.json" in files or "paired_predictions.csv" in files):
            yield run, run / "metrics.json", run / "paired_predictions.csv", True
        if "metrics" in dirs:
            folder = run / "metrics"
            for stem in sorted({p.stem for p in folder.iterdir() if p.suffix in (".json", ".csv")}):
                yield run, folder / (stem + ".json"), folder / (stem + ".csv"), False
        prune = {
            "adversarial",
            "metrics",
            "samples",
            "assets",
            "clean_cache",
            "clean",
            "adv",
            "clean_selected",
            "runtime_snapshot",
            "__pycache__",
        }
        if paired:
            prune.add("classifier")
        dirs[:] = sorted(d for d in dirs if d not in prune)


def source_for_defense(cfg, sources):
    raw = PurePosixPath(path_key(cfg.get("input", "")))
    if raw.name != "adversarial":
        return None
    path = str(raw.parent)
    owners = sources.get(("path", path), set())
    if not owners:
        relative = project_relative(path)
        if is_absolute(path):
            windows = path.startswith("//") or path[1:3] == ":/"
            key = "declared_relative_windows" if windows else "declared_relative"
            owners = sources.get((key, relative), set())
        else:
            owners = sources.get(("relative", relative or path), set())
    return next(iter(owners)) if len(owners) == 1 else None


# 只有匹配样本、完成标记及配置的结果才进入论文对照表。
def build_report(roots, manifest):
    reference = read_json(ROOT / "configs/paper_asr.json")
    expected = {}
    for table, spec in reference["tables"].items():
        for row in spec["rows"]:
            for target, value in zip(spec["targets"], row["asr_pct"]):
                key = (table, row["source"], row["method"], target)
                expected[key] = value
    comparisons = defaultdict(list)
    averages = defaultdict(dict)
    figure3 = defaultdict(dict)
    audited, errors, seen = [], [], set()
    sources = defaultdict(set)
    files = [
        (root, run, metric, pairs, defense)
        for root in roots
        for run, metric, pairs, defense in record_files(root, sources)
    ]
    # Independent defense folders can precede their source in either traversal or CLI order.
    files.sort(key=lambda item: item[-1])
    names = Counter(root.name for root in roots)
    labels = {
        root: root.name if names[root.name] == 1 else "%s#%d" % (root.name, i)
        for i, root in enumerate(roots, 1)
    }

    def report_path(path):
        for root in roots:
            if root == path or root in path.parents:
                return (Path(labels[root]) / path.relative_to(root)).as_posix()

    verified_ensembles = set()
    for root, run, metric, pairs, defense in files:
        if metric in seen:
            continue
        seen.add(metric)
        try:
            cfg = config(run)
            target = cfg["defense"] if defense else metric.stem
            if not defense and read_json(metric)["model"] != target:
                raise ValueError("Model name differs from filename")
            defended = defense or read_json(metric).get("evaluation_kind") == "defended"
            stats = audit_pair(metric, pairs, manifest, defended)
            parent = source_for_defense(cfg, sources) if defense else None
            group = protocol_group(cfg, run, defense, parent, sources)
            if (defended and not defense) or (defense and parent not in verified_ensembles):
                group = None
            metadata = config(parent) if parent else cfg.get("_launcher", cfg)
            record = dict(
                path=metric.relative_to(root).as_posix(),
                input=labels[root],
                target=target,
                source=metadata.get("source"),
                method=metadata.get("method"),
                policy=cfg.get("cut_policy"),
                evaluation_kind="defended" if defended else "classifier",
                linked_input_run=report_path(parent) if parent else None,
                run_complete_marker=(run / "COMPLETE").is_file(),
                protocol_config=(
                    (run / ("config.txt" if "_launcher" in cfg else "config.json"))
                    .relative_to(root)
                    .as_posix()
                    if "_launcher" in cfg or (run / "config.json").is_file()
                    else None
                ),
                **stats,
            )
            idx = len(audited)
            key = (*group, target) if group else None
            if stats["canonical_cohort"] and key in expected:
                value = stats["asr_pct"]
                comparisons[key].append(
                    {
                        "record_index": idx,
                        "asr_pct": value,
                        "delta_pp": round(value - expected[key], 6),
                    }
                )
                if group[0] == "4":
                    averages[(group, parent)].setdefault(target, []).append((idx, value))
                if group[0] == "3":
                    verified_ensembles.add(run)
                record["scope"] = "full_cohort_supplemented_protocol"
            else:
                record["scope"] = (
                    "partial_cohort" if not stats["canonical_cohort"] else "outside_table_protocol"
                )
            if (
                stats["canonical_cohort"]
                and group
                and group[1] == "inception_v3"
                and (group[0] == "fig3" or group == ("1", "inception_v3", "BSR"))
            ):
                if group[0] == "fig3":
                    record["scope"] = "full_cohort_ablation"
                if target != group[1]:
                    figure3[(group[2], report_path(run))][target] = idx
            audited.append(record)
        except ERRORS as exc:
            errors.append({"metric": report_path(metric), "error": str(exc)})
    defense_names = set(reference["tables"]["4"]["targets"]) - {"Average"}
    for (group, parent), targets in averages.items():
        if set(targets) == defense_names and all(len(rows) == 1 for rows in targets.values()):
            key = (*group, "Average")
            value = sum(rows[0][1] for rows in targets.values()) / len(targets)
            comparisons[key].append(
                {
                    "record_indices": sorted(rows[0][0] for rows in targets.values()),
                    "asr_pct": value,
                    "delta_pp": round(value - expected[key], 6),
                }
            )
    cells = []
    for key, ref in expected.items():
        table, source, method, target = key
        values = comparisons[key]
        status = (
            "measured"
            if values
            else "pam_unavailable" if "PAM" in method else "no_verified_measurement"
        )
        cells.append(
            dict(
                table=int(table),
                source=source,
                method=method,
                target=target,
                paper_pct=ref,
                status=status,
                measurements=values,
            )
        )
    targets = set(reference["tables"]["1"]["targets"]) - {"inception_v3"}
    ablations = []
    for (method, run), indices in figure3.items():
        if set(indices) == targets:
            mean = sum(audited[i]["asr_pct"] for i in indices.values()) / len(indices)
            ablations.append(
                dict(method=method, run=run, record_indices=indices, mean_blackbox_asr_pct=mean)
            )
    return dict(
        paper_source=reference["reference"],
        searched=[labels[p] for p in roots],
        scope_note="Measurement requires a matching formal configuration, a COMPLETE marker, and the same 1000 image IDs and labels. Delta is measured minus published ASR in percentage points. Multiple eligible runs are retained separately. These checks do not establish exact equivalence to the authors' protocol.",
        denominator_note="Main ASR uses all images and counts abstention as a failure of classification. Conditional ASR uses clean-correct images. Accepted ASR excludes abstentions. A zero denominator is represented by null.",
        canonical_n=len(manifest),
        cohort_labels_sha256=cohort_digest(manifest),
        status_counts=dict(Counter(c["status"] for c in cells)),
        valid_paired_records=audited,
        invalid_records=errors,
        table_cells=cells,
        figure3_six_target_means=ablations,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, help="Directories containing saved records")
    parser.add_argument("--labels", type=Path, default=ROOT / "assets/dev_data/val_rs.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/table_audit.json")
    args = parser.parse_args()
    roots = args.runs or [
        p for p in (ROOT / "runs", ROOT.parent / "run" / "runs", ROOT / "validation") if p.is_dir()
    ]
    if not roots or not all(p.is_dir() for p in roots):
        parser.error("Select existing input directories with --runs")
    manifest = labels_by_name(read_csv(args.labels))
    if cohort_digest(manifest) != COHORT_SHA256:
        parser.error("The image IDs and labels differ from the project's frozen 1000-image cohort")
    report = build_report([p.resolve() for p in roots], manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        json.dump(report, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
    print(
        "Verified paired records:",
        len(report["valid_paired_records"]),
        "Invalid:",
        len(report["invalid_records"]),
    )
    print("Paper cells:", report["status_counts"], "Output:", args.output)
    return 1 if report["invalid_records"] else 0


if __name__ == "__main__":
    sys.exit(main())
