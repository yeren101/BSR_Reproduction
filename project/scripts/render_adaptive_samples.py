# 中文阅读说明：裁切与旋转的可视化
# 输入/输出：读取切割记录和原图，输出便于检查的分块示意。
# 核对重点：示意图不等于捕获了攻击迭代中每个真实梯度输入。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Auditable operator samples with actual TFA rotation, separate from attack iterations."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
import tensorflow_addons as tfa
from adaptive_geometry import plan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--count", type=int, default=5)
    a = p.parse_args()
    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    data = Path(a.data)
    rows = sorted(csv.DictReader((data / "val_rs.csv").open()), key=lambda r: r["filename"])[
        : a.count
    ]
    out = run / "samples"
    out.mkdir(exist_ok=False)
    rng = np.random.RandomState(cfg["seed"])
    manifest = []
    records = (
        json.loads((run / "cut_records.json").read_text())
        if (run / "cut_records.json").exists()
        else []
    )
    cuts = {}
    for r in records:
        if r["filename"] not in cuts or r["copy"] < cuts[r["filename"]]["copy"]:
            cuts[r["filename"]] = r
    tile = tf.placeholder(tf.float32, [1, None, None, 3])
    angle = tf.placeholder(tf.float32, [])
    rot = tfa.image.rotate(tile, angle, interpolation="BILINEAR")
    with tf.Session(config=tf.ConfigProto(device_count={"GPU": 0})) as sess:
        for row in rows:
            name = row["filename"]
            image = np.asarray(Image.open(data / "val_rs" / name).convert("RGB"))
            folder = out / Path(name).stem
            folder.mkdir()
            record = cuts.get(name)
            y, x = (
                (record["cut_y"], record["cut_x"])
                if record
                else (int(rng.randint(8, 292)), int(rng.randint(8, 292)))
            )
            Image.fromarray(image).save(folder / "original.png")
            draw = Image.fromarray(image.copy())
            pen = ImageDraw.Draw(draw)
            pen.line((x, 0, x, 298), fill="red", width=2)
            pen.line((0, y, 298, y), fill="red", width=2)
            draw.save(folder / "cuts.png")
            yy = [0, y, 299]
            xx = [0, x, 299]
            tiles = []
            angles = []
            for i in range(2):
                result = []
                for j in range(2):
                    crop = image[yy[i] : yy[i + 1], xx[j] : xx[j + 1]]
                    Image.fromarray(crop).save(folder / ("crop_%d_%d.png" % (i, j)))
                    value = rng.normal(0, 0.2)
                    while abs(value) > 0.4:
                        value = rng.normal(0, 0.2)
                    if cfg["cut_policy"] != "random" and abs(value) < 0.05:
                        value = 0.05 if value >= 0 else -0.05
                    rotated = sess.run(
                        rot, {tile: crop[None].astype("float32") / 127.5 - 1, angle: value}
                    )[0]
                    pixels = np.rint(np.clip((rotated + 1) * 127.5, 0, 255)).astype("uint8")
                    Image.fromarray(pixels).save(folder / ("rotated_%d_%d.png" % (i, j)))
                    result.append(pixels)
                    angles.append(float(value))
                tiles.append(np.concatenate(result, axis=1))
            Image.fromarray(np.concatenate(tiles[::-1], axis=0)).save(
                folder / "shuffled_rotated.png"
            )
            manifest.append(
                dict(
                    filename=name,
                    cut_y=y,
                    cut_x=x,
                    angles_rad=angles,
                    row_order=[1, 0],
                    column_order=[0, 1],
                    purpose="Separate clean operator diagnostic, not captured attack gradient inputs",
                    cut_record=record,
                )
            )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
