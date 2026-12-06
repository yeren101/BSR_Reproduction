# 中文阅读说明：配对实验的像素与位置控制
# 输入/输出：生成平衡计划、放置主体并与背景合成；load_protocol选择样本量。
# 核对重点：实验1与3复用同一主体RGB和掩码，实验2有意改变主体几何。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Pixel-controlled paired compositing. No detector or classifier imports."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


# 逐块计算SHA256，避免为校验而把整个大文件一次读入内存。
def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


# 对排序后的配置JSON取哈希，用于识别不同实验协议。
def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


# 裁出透明主体，等比例缩放后放置在指定中心；同时返回RGB、二值掩码和框。
def place(cutout, center, fraction, size=299):
    """One shared RGB foreground and binary alpha for experiments 1 and 3."""
    rgba = np.asarray(cutout.convert("RGBA"))
    yy, xx = np.where(rgba[:, :, 3] > 127)
    if not len(xx):
        raise ValueError("Empty foreground")
    crop = Image.fromarray(rgba[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1])
    scale = fraction * size / max(crop.size)
    wh = tuple(max(1, round(v * scale)) for v in crop.size)
    # RGB and alpha are resampled independently; same exact RGB is reused.
    rgb = np.asarray(crop.convert("RGB").resize(wh, Image.Resampling.LANCZOS))
    alpha = np.asarray(crop.getchannel("A").resize(wh, Image.Resampling.NEAREST)) > 127
    x = round(center[0] * size - wh[0] / 2)
    y = round(center[1] * size - wh[1] / 2)
    if x < 0 or y < 0 or x + wh[0] > size or y + wh[1] > size:
        raise ValueError("Foreground clipped by canvas")
    foreground = np.zeros((size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), bool)
    foreground[y : y + wh[1], x : x + wh[0]] = rgb
    mask[y : y + wh[1], x : x + wh[0]] = alpha
    return foreground, mask, [x, y, x + wh[0], y + wh[1]]


# 只替换掩码外背景，掩码内主体RGB逐像素复用。
def compose(foreground, mask, background):
    bg = np.asarray(
        background.convert("RGB").resize((mask.shape[1], mask.shape[0]), Image.Resampling.LANCZOS)
    ).copy()
    bg[mask] = foreground[mask]
    return Image.fromarray(bg)


# 只调整样本总数、每象限数和每类实例数，保留攻击与模型配置。
def load_protocol(count=1000):
    """Keep the model/attack recipe fixed while balancing the cohort size."""
    config = json.loads((ROOT / "configs/paired_bsr/protocol.json").read_text())
    classes = len(config["classes"])
    if not isinstance(count, int) or count <= 0 or not classes or count % (4 * classes):
        raise ValueError("Count must be a positive multiple of four times the class count")
    config.update(n=count, per_quadrant=count // 4, subjects_per_class=count // classes)
    return config


# 按类别和象限建立固定ID与种子，拒绝总数或象限分布不平衡的配置。
def make_plan(config):
    n = config["n"]
    if n <= 0 or n % 4 or config["per_quadrant"] != n // 4 or config["subjects_per_class"] % 4:
        raise ValueError("Protocol must balance each class across four quadrants")
    points = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
    rows = []
    for c in config["classes"]:
        for j in range(config["subjects_per_class"]):
            i = len(rows)
            q = j % 4
            rows.append(
                dict(
                    id="pair_%04d" % i,
                    filename="pair_%04d.png" % i,
                    label=c["label"],
                    category=c["name"],
                    quadrant=q,
                    center=list(points[q]),
                    seed=config["seed"] + 1009 * i,
                    subject_prompt="A realistic photograph of one single "
                    + c["name"]
                    + ", full object visible, isolated on pure white background, no text, no other objects.",
                    background_prompt="A realistic photograph of " + c["background_prompt"] + ".",
                )
            )
    if len(rows) != n or any(
        sum(r["quadrant"] == q for r in rows) != config["per_quadrant"] for q in range(4)
    ):
        raise ValueError("Plan does not match the configured count and quadrant balance")
    return rows
