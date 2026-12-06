# 中文阅读说明：新增裁切方法的注意力缓存
# 输入/输出：使用指定源模型的干净图建立热图和特征缓存。
# 核对重点：缓存需与模型及数据目录相匹配，不能借用目标模型信息。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Grad-CAM and fine input-logit-gradient maps on clean images, source model only."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
import tf_slim as slim
from evaluate import ROOT, SPECS
from adaptive_geometry import normalize, peaks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=list(SPECS)[:4], default="inception_v3")
    p.add_argument("--data", default=str(ROOT / "assets/dev_data"))
    p.add_argument("--output", required=True)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    (out / "heatmaps").mkdir()
    (out / "features").mkdir()
    (out / "overlays").mkdir()
    data = Path(a.data)
    rows = sorted(csv.DictReader((data / "val_rs.csv").open()), key=lambda r: r["filename"])
    fn, scope, varscope, ckpt, _ = SPECS[a.source]
    x = tf.placeholder(tf.float32, [1, 299, 299, 3])
    with slim.arg_scope(scope()):
        logits, ends = fn(x, num_classes=1001, is_training=False, scope=varscope)
    layer = {
        "inception_v3": "Mixed_7c",
        "inception_v4": "Mixed_7d",
        "inception_resnet_v2": "Conv2d_7b_1x1",
        "resnet_v2": "resnet_v2_101/block4",
    }[a.source]
    if layer not in ends:
        raise KeyError(
            "Expected feature layer unavailable: " + layer + "; available=" + str(list(ends))
        )
    act = ends[layer]
    label = tf.argmax(logits, 1)
    score = tf.reduce_sum(logits * tf.one_hot(label, 1001))
    dact = tf.gradients(score, act)[0]
    cam = tf.nn.relu(
        tf.reduce_sum(act * tf.reduce_mean(dact, [1, 2], keepdims=True), 3, keepdims=True)
    )
    cam = tf.image.resize_images(cam, [299, 299])[0, :, :, 0]
    fine = tf.reduce_mean(tf.abs(tf.gradients(score, x)[0]), 3)[0]
    saver = tf.train.Saver(slim.get_model_variables(scope=varscope))
    cfg = tf.ConfigProto()
    cfg.gpu_options.allow_growth = True
    metadata = []
    with tf.Session(config=cfg) as sess:
        saver.restore(sess, str(ROOT / "assets/models" / ckpt))
        for row in rows:
            file = data / "val_rs" / row["filename"]
            im = np.asarray(Image.open(file).convert("RGB"), dtype="float32")
            c, f, y = sess.run([cam, fine, label], {x: im[None] / 127.5 - 1})
            fallback = bool(not np.isfinite(c).all() or c.max() <= 0)
            c = normalize(c if not fallback else gaussian_filter(f, 3))
            f = normalize(gaussian_filter(f, 2) * (c / c.max() + 0.1))
            for folder, value in [("heatmaps", c), ("features", f)]:
                np.save(out / folder / (file.stem + ".npy"), value.astype("float32"))
            color = np.stack([c / c.max(), np.zeros_like(c), 1 - c / c.max()], -1) * 255
            Image.fromarray(np.uint8(np.clip(0.6 * im + 0.4 * color, 0, 255))).save(
                out / "overlays" / file.name
            )
            metadata.append(
                dict(
                    filename=file.name,
                    predicted_label=int(y[0]),
                    cam_fallback=fallback,
                    feature_points=peaks(f),
                    semantic_part_labels=False,
                )
            )
            print("Cached", file.name, flush=True)
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                source=a.source,
                clean_data=str(data.resolve()),
                feature_layer=layer,
                method="Grad-CAM + smoothed input-logit gradient; semantic parts not guaranteed",
                images=metadata,
            ),
            indent=2,
        )
    )
    (out / "COMPLETE").touch()


if __name__ == "__main__":
    main()
