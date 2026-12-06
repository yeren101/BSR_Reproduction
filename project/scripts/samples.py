# 中文阅读说明：原始BSR算子样本导出
# 输入/输出：保存原图、随机分块、旋转块和拼接图以及对应元数据。
# 核对重点：用于解释算子，不能当作最终对抗PNG或ASR结果。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Export actual TF block rotation/crop samples, not adversarial outputs. CPU supported."""
import argparse, json, math
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
import tensorflow_addons as tfa

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--count", type=int, default=5)
p.add_argument("--angle", type=float, default=0.2)
p.add_argument("--mode", choices=["truncated", "uniform"], default="truncated")
p.add_argument("--blocks", type=int, default=2)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
assert a.blocks >= 1 and a.count >= 1
np.random.seed(a.seed)
tf.set_random_seed(a.seed)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=False)
manifest = []


def lengths(n):
    r = np.random.uniform(size=a.blocks)
    r = np.round(r * n / r.sum()).astype(int)
    r[r.argmax()] += n - r.sum()
    return r.tolist()


def save(t, path):
    Image.fromarray(np.rint(np.clip((t + 1) * 127.5, 0, 255)).astype("uint8")).save(path)


with tf.Session() as sess:
    for f in sorted((Path(a.data) / "val_rs").glob("*.png"))[: a.count]:
        d = out / f.stem
        d.mkdir()
        x = np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 127.5 - 1
        save(x, d / "original.png")
        hs, ws = lengths(x.shape[0]), lengths(x.shape[1])
        hp = np.random.permutation(a.blocks).tolist()
        wp = np.random.permutation(a.blocks).tolist()
        ys = np.cumsum([0] + hs)
        xs = np.cumsum([0] + ws)
        blocks = {}
        meta = []
        for i in range(a.blocks):
            for j in range(a.blocks):
                crop = x[ys[i] : ys[i + 1], xs[j] : xs[j + 1]]
                if crop.size == 0:
                    raise ValueError("Zero-sized random block; choose another seed")
                angle = (
                    tf.random_uniform([1], -a.angle, a.angle)
                    if a.mode == "uniform"
                    else tf.truncated_normal([1], stddev=a.angle)
                )
                rot = tfa.image.rotate(tf.constant(crop[None]), angle, interpolation="BILINEAR")
                angle_v, rot_v = sess.run([angle, rot])
                blocks[i, j] = rot_v[0]
                save(crop, d / f"crop_{i}_{j}.png")
                save(rot_v[0], d / f"rotated_{i}_{j}.png")
                meta.append(
                    dict(
                        block=[i, j],
                        box_xyxy=[int(xs[j]), int(ys[i]), int(xs[j + 1]), int(ys[i + 1])],
                        angle_rad=float(angle_v[0]),
                        angle_deg=float(angle_v[0] * 180 / math.pi),
                    )
                )
        y = np.concatenate([np.concatenate([blocks[i, j] for j in wp], axis=1) for i in hp], axis=0)
        save(y, d / "bsr.png")
        manifest.append(
            dict(
                filename=f.name,
                seed=a.seed,
                blocks_per_axis=a.blocks,
                purpose="BSR operator diagnostic; not captured attack gradient input",
                row_perm=hp,
                col_perm=wp,
                mode=a.mode,
                angle_parameter=a.angle,
                blocks=meta,
            )
        )
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(out)
