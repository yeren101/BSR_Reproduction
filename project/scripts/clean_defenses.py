# 中文阅读说明：防御方法的干净基线
# 输入/输出：在未加攻击扰动的输入上评测防御和分类器。
# 核对重点：随机防御可能弃权，需保留原始记录并明确分母。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Clean-image top-1 denominators for three deterministic Table 4 defense settings."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import __version__ as pillow_version
from clean_baseline import ROOT, load_dataset, measure, sha256, tf
from defense_tf import make_preprocessor


SETTINGS = {
    "Bit-RD": {"bits": 4},
    "JPEG": {},
    "FD": {"fd_border": "edge304"},
}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def origin(path):
    path = path.resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def compare_reference(folder, defense, transform, images, rows):
    files = {r["filename"]: i for i, r in enumerate(rows)}
    prior = read_csv(folder / defense / "paired_predictions.csv")
    if not prior or len({r["filename"] for r in prior}) != len(prior):
        raise ValueError("Empty or ambiguous paired reference: " + defense)
    for record in prior:
        name = record["filename"]
        index = files[name]
        if (
            int(record["label"]) != rows[index]["label"]
            or int(record["clean_prediction"]) != rows[index][defense]
        ):
            raise ValueError("Paired prediction differs for %s/%s" % (defense, name))
        saved = folder / defense / "clean/processed_float" / (Path(name).stem + ".npy")
        actual = transform(images[index].astype(np.float32))
        expected = np.load(saved, allow_pickle=False)
        if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
            raise ValueError("Paired classifier input differs for %s/%s" % (defense, name))
    return {
        "count": len(prior),
        "filenames": [r["filename"] for r in prior],
        "float_tensors_exact": True,
        "clean_top1_exact": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "validation/clean_defenses_1000")
    parser.add_argument(
        "--batch", type=int, default=1, help="Historical paired run uses batch size 1"
    )
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument(
        "--paired-reference", type=Path, help="Verify stored clean tensors and predictions"
    )
    parser.add_argument(
        "--raw-predictions", type=Path, help="Clean baseline predictions.csv for paired changes"
    )
    args = parser.parse_args()
    if args.output.exists() or min(args.batch, args.threads) < 1:
        parser.error("Choose a new output directory and positive batch/thread counts")
    manifest = {
        r["path"]: r["sha256"] for r in json.loads((ROOT / "assets/manifest.json").read_text())
    }
    rows, images, labels_hash = load_dataset(manifest)
    model = "inception_v3"
    checkpoint = "assets/models/inception_v3.ckpt"
    weights_hash = sha256(ROOT / checkpoint)
    if weights_hash != manifest[checkpoint]:
        raise ValueError("Inception-v3 checkpoint differs from the project manifest")
    summary = dict(
        n=len(rows),
        classifier=model,
        checkpoint=checkpoint,
        checkpoint_sha256=weights_hash,
        labels="assets/dev_data/val_rs.csv",
        labels_sha256=labels_hash,
        tensorflow=tf.__version__,
        pillow=pillow_version,
        batch=args.batch,
        threads=args.threads,
        device="CPU",
        classifier_input="Preprocessed RGB floating point in [0,255], divided by 127.5, minus 1",
        jpeg_quality=75,
        defenses={},
        table4_exact=False,
    )
    if args.raw_predictions:
        raw = read_csv(args.raw_predictions)
        by_name = {r["filename"]: r for r in raw}
        if len(raw) != len(rows) or set(by_name) != {r["filename"] for r in rows}:
            raise ValueError("Raw baseline and clean input do not have the same inventory")
        for row in rows:
            reference = by_name[row["filename"]]
            if int(reference["label"]) != row["label"] or reference["sha256"] != row["sha256"]:
                raise ValueError("Raw baseline input mismatch: " + row["filename"])
            row["raw_prediction"] = int(reference[model])
        summary["raw_predictions"] = origin(args.raw_predictions)
        summary["raw_predictions_sha256"] = sha256(args.raw_predictions)
        summary["raw_correct"] = sum(r["raw_prediction"] == r["label"] for r in rows)
    if args.paired_reference:
        summary["paired_reference"] = origin(args.paired_reference)
    for defense, settings in SETTINGS.items():
        transform = make_preprocessor(defense, **settings)
        start = time.perf_counter()
        predicted = measure(model, images, args.batch, args.threads, preprocess=transform)
        for row, prediction in zip(rows, predicted):
            row[defense] = prediction
        correct = sum(r[defense] == r["label"] for r in rows)
        item = dict(
            correct=correct,
            accuracy=correct / len(rows),
            seconds=round(time.perf_counter() - start, 3),
            settings={"quality": 75} if defense == "JPEG" else settings,
        )
        if args.raw_predictions:
            item["correct_to_wrong"] = sum(
                r["raw_prediction"] == r["label"] != r[defense] for r in rows
            )
            item["wrong_to_correct"] = sum(
                r["raw_prediction"] != r["label"] == r[defense] for r in rows
            )
        if args.paired_reference:
            item["reference_check"] = compare_reference(
                args.paired_reference, defense, transform, images, rows
            )
        summary["defenses"][defense] = item
        print(
            "%s: %d/%d correct, %.1f seconds" % (defense, correct, len(rows), item["seconds"]),
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=str(args.output.parent)) as tmp:
        result = Path(tmp) / "results"
        result.mkdir()
        with (result / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (result / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        result.rename(args.output)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
