# 中文阅读说明：干净图像基线评测
# 输入/输出：加载指定分类器，对干净图像记录预测、正确数和准确率。
# 核对重点：后续条件ASR需要参考干净预测，避免把原本错分计作攻击新效果。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Measure clean top-1 accuracy and the all-model-correct subset on the 1000-image benchmark."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
from PIL import Image
from evaluate import ROOT, SPECS, slim, tf


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dataset(manifest):
    data = ROOT / "assets/dev_data"
    labels = data / "val_rs.csv"
    labels_hash = sha256(labels)
    if labels_hash != manifest[labels.relative_to(ROOT).as_posix()]:
        raise ValueError("val_rs.csv differs from assets/manifest.json")
    with labels.open(newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["filename"])
    names = {r["filename"] for r in rows}
    if (
        len(rows) != 1000
        or len(names) != 1000
        or names != {p.name for p in (data / "val_rs").glob("*.png")}
    ):
        raise ValueError("Expected 1000 distinct labeled images matching val_rs/ exactly")
    images = np.empty((len(rows), 299, 299, 3), dtype=np.uint8)
    for index, row in enumerate(rows):
        path = data / "val_rs" / row["filename"]
        payload = path.read_bytes()
        row["sha256"] = hashlib.sha256(payload).hexdigest()
        if row["sha256"] != manifest[path.relative_to(ROOT).as_posix()]:
            raise ValueError("Image differs from assets/manifest.json: " + row["filename"])
        row["label"] = int(row["label"])
        if not 1 <= row["label"] <= 1000:
            raise ValueError("Invalid label for " + row["filename"])
        with Image.open(io.BytesIO(payload)) as image:
            if image.mode != "RGB" or image.size != (299, 299):
                raise ValueError("Expected 299x299 RGB image: " + row["filename"])
            images[index] = np.asarray(image)
    return rows, images, labels_hash


def measure(model, images, batch, threads, preprocess=None):
    fn, scope, varscope, checkpoint, key = SPECS[model]
    graph = tf.Graph()
    with graph.as_default(), tf.device("/CPU:0"):
        inputs = tf.placeholder(tf.float32, [None, 299, 299, 3])
        with slim.arg_scope(scope()):
            _, endpoints = fn(inputs, num_classes=1001, is_training=False, scope=varscope)
        output = tf.argmax(endpoints[key], 1)
        saver = tf.train.Saver(slim.get_model_variables(scope=varscope))
    config = tf.ConfigProto(
        device_count={"GPU": 0},
        intra_op_parallelism_threads=threads,
        inter_op_parallelism_threads=2,
    )
    predictions = []
    with tf.Session(graph=graph, config=config) as session:
        saver.restore(session, str(ROOT / "assets/models" / checkpoint))
        for i in range(0, len(images), batch):
            values = images[i : i + batch].astype(np.float32)
            if preprocess is not None:
                values = np.stack([preprocess(image) for image in values])
            predictions.extend(session.run(output, {inputs: values / 127.5 - 1}).tolist())
            if len(predictions) // 250 != i // 250:
                print("%s: %d/%d" % (model, len(predictions), len(images)), flush=True)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "validation/clean_baseline_1000",
        help="New directory for the verified predictions and summary",
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6, help="TensorFlow CPU intra-op threads")
    args = parser.parse_args()
    if min(args.batch, args.threads) < 1:
        parser.error("batch and threads must be positive")
    if args.output.exists():
        parser.error("output exists; choose another directory with --output")
    manifest = {
        r["path"]: r["sha256"] for r in json.loads((ROOT / "assets/manifest.json").read_text())
    }
    rows, images, labels_hash = load_dataset(manifest)
    summary = dict(
        n=len(rows),
        data="assets/dev_data/val_rs",
        labels="assets/dev_data/val_rs.csv",
        labels_sha256=labels_hash,
        input_inventory="predictions.csv",
        input_filename_mapping="assets/dev_data/source_mapping.json",
        weight_sources="configs/remote_assets.json",
        manifest="assets/manifest.json",
        normalization="RGB uint8 converted to float32, divided by 127.5, minus 1",
        tensor_layout="NHWC",
        top1="argmax over all 1001 entries (includes background, index 0)",
        tensorflow=tf.__version__,
        device="CPU",
        batch=args.batch,
        threads=args.threads,
        models={},
    )
    for model, spec in SPECS.items():
        prefix = "assets/models/" + spec[3]
        weights = {
            p: digest for p, digest in manifest.items() if p == prefix or p.startswith(prefix + ".")
        }
        if not weights or any(sha256(ROOT / p) != digest for p, digest in weights.items()):
            raise ValueError("Unverified checkpoint: " + prefix)
        start = time.perf_counter()
        predicted = measure(model, images, args.batch, args.threads)
        for row, prediction in zip(rows, predicted):
            row[model] = prediction
        correct = sum(r[model] == r["label"] for r in rows)
        elapsed = time.perf_counter() - start
        summary["models"][model] = dict(
            correct=correct,
            accuracy=correct / len(rows),
            weights=weights,
            seconds=round(elapsed, 3),
        )
        print("%s: %d/%d correct, %.1f seconds" % (model, correct, len(rows), elapsed), flush=True)
    for row in rows:
        row["all_models_correct"] = int(all(row[m] == row["label"] for m in SPECS))
    summary["all_models_correct"] = sum(r["all_models_correct"] for r in rows)
    summary["all_models_accuracy"] = summary["all_models_correct"] / len(rows)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=str(args.output.parent)) as staging:
        results = Path(staging) / "results"
        results.mkdir()
        with (results / "predictions.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(
                out, fieldnames=["filename", "label", "sha256", *SPECS, "all_models_correct"]
            )
            writer.writeheader()
            writer.writerows(rows)
        (results / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        results.rename(args.output)
    print(
        "All seven correct: %d/%d. Saved to %s"
        % (summary["all_models_correct"], len(rows), args.output)
    )


if __name__ == "__main__":
    main()
