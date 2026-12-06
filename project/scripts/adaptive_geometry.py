# 中文阅读说明：自适应分块的几何运算
# 输入/输出：输入热图、特征和可选部位框，输出切割坐标与可微分图像变换。
# 核对重点：这是新增方法的实现，不属于作者原始随机BSR。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""New research policies, not the original BSR method. No target-model queries."""
import numpy as np


def normalize(value):
    value = np.maximum(np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0), 0).astype("float64")
    total = value.sum()
    return value / total if total > 1e-20 else np.ones_like(value) / value.size


def masses(heat, y, x):
    return np.array(
        [heat[:y, :x].sum(), heat[:y, x:].sum(), heat[y:, :x].sum(), heat[y:, x:].sum()]
    )


def peaks(heat, count=4, separation=36):
    work = heat.copy()
    points = []
    yy, xx = np.indices(work.shape)
    for _ in range(count):
        y, x = np.unravel_index(np.argmax(work), work.shape)
        if work[y, x] <= 0:
            break
        points.append([int(y), int(x), float(work[y, x])])
        work[(yy - y) ** 2 + (xx - x) ** 2 < separation**2] = 0
    return points


def select_cut(heat, rng, policy="subject", points=None, min_side=8):
    heat = normalize(heat)
    height, width = heat.shape
    if policy == "random_control":
        y = int(rng.randint(min_side, height - min_side + 1))
        x = int(rng.randint(min_side, width - min_side + 1))
        mass = masses(heat, y, x)
        return (
            y,
            x,
            dict(
                block_mass=mass.tolist(),
                max_block_mass=float(mass.max()),
                mass_target_met=bool(mass.max() <= 0.8),
                feature_points=points or [],
            ),
        )
    fy = np.cumsum(heat.sum(1))
    fx = np.cumsum(heat.sum(0))
    candidates = []
    for _ in range(32):
        y = int(
            np.clip(np.searchsorted(fy, rng.uniform(0.35, 0.65)) + 1, min_side, height - min_side)
        )
        x = int(
            np.clip(np.searchsorted(fx, rng.uniform(0.35, 0.65)) + 1, min_side, width - min_side)
        )
        candidates.append((y, x))
    if policy in ["features", "feature_spread"] and points:
        ys = sorted(set([float(p[0]) for p in points]))
        xs = sorted(set([float(p[1]) for p in points]))
        ys = [int((a + b) / 2) for a, b in zip(ys[:-1], ys[1:])]
        xs = [int((a + b) / 2) for a, b in zip(xs[:-1], xs[1:])]
        for y in ys:
            for x in xs:
                if min_side <= y <= height - min_side and min_side <= x <= width - min_side:
                    candidates.append((y, x))

    def score(cut):
        y, x = cut
        mass = masses(heat, y, x)
        split = 1 - float(mass.max())
        if policy not in ["features", "feature_spread"] or not points:
            return split
        ids = [int(p[0] >= y) * 2 + int(p[1] >= x) for p in points]
        separated = sum(a != b for i, a in enumerate(ids) for b in ids[i + 1 :])
        pairs = max(1, len(ids) * (len(ids) - 1) / 2)
        if policy == "feature_spread":
            crossed = sum(abs(float(p[0]) - y) < 6 or abs(float(p[1]) - x) < 6 for p in points)
            return separated / pairs, -crossed / len(points), split
        return split + 0.5 * separated / pairs

    feasible = [cut for cut in candidates if masses(heat, *cut).max() <= 0.8]
    y, x = max(feasible or candidates, key=score)
    mass = masses(heat, y, x)
    ids = [int(p[0] >= y) * 2 + int(p[1] >= x) for p in points or []]
    pairs = max(1, len(ids) * (len(ids) - 1) / 2)
    separation = sum(a != b for i, a in enumerate(ids) for b in ids[i + 1 :]) / pairs
    return (
        y,
        x,
        dict(
            block_mass=mass.tolist(),
            max_block_mass=float(mass.max()),
            mass_target_met=bool(mass.max() <= 0.8),
            feature_points=points or [],
            feature_pair_separation=float(separation),
        ),
    )


def plan(
    heatmaps, filenames, copies=20, seed=0, policy="subject", feature_maps=None, part_boxes=None
):
    rng = np.random.RandomState(seed)
    cuts = []
    records = []
    for index, (heat, name) in enumerate(zip(heatmaps, filenames)):
        points = []
        if policy in ["features", "feature_spread"]:
            if part_boxes and name in part_boxes:
                for box in part_boxes[name]:
                    x0, y0, x1, y1 = box["box_xyxy"]
                    if not (0 <= x0 < x1 <= 299 and 0 <= y0 < y1 <= 299):
                        raise ValueError("Invalid part box for " + name)
                points = [
                    [
                        (box["box_xyxy"][1] + box["box_xyxy"][3]) / 2,
                        (box["box_xyxy"][0] + box["box_xyxy"][2]) / 2,
                        float(box.get("score", 1)),
                    ]
                    for box in part_boxes[name]
                ]
            else:
                points = peaks(
                    normalize(feature_maps[index] if feature_maps is not None else heat),
                    count=6 if policy == "feature_spread" else 4,
                    separation=24 if policy == "feature_spread" else 36,
                )
        per = []
        for copy in range(copies):
            y, x, record = select_cut(heat, rng, policy, points)
            per.append([y, x])
            record["point_source"] = (
                "provided_part_boxes"
                if policy in ["features", "feature_spread"] and part_boxes and name in part_boxes
                else (
                    "automatic_discriminative_peaks"
                    if policy in ["features", "feature_spread"]
                    else "not_used"
                )
            )
            if record["point_source"] == "provided_part_boxes":
                record["part_labels"] = [box.get("name", "unnamed") for box in part_boxes[name]]
            records.append(
                dict(filename=name, copy=copy, cut_y=y, cut_x=x, policy=policy, **record)
            )
        cuts.append(per)
    return np.asarray(cuts, dtype="int32"), records


def transform_tf(tf, tfa, images, cuts, copies, seed):
    """Every sample uses its own clean-image-derived grid; gradients pass through crops."""
    transformed = []
    for copy in range(copies):
        # Cyclic ordering always moves rows and/or columns; it cannot be identity.
        which = 1 + (copy % 3)
        swap_rows = bool(which & 1)
        swap_cols = bool(which & 2)

        def one(values):
            image, cut = values
            y, x = cut[0], cut[1]
            blocks = [[image[:y, :x], image[:y, x:]], [image[y:, :x], image[y:, x:]]]
            rotated = []
            for row in blocks:
                rr = []
                for tile in row:
                    angle = tf.truncated_normal([], stddev=0.2)
                    # Declared new-method choice: avoid effectively zero rotations.
                    angle = tf.where(tf.abs(angle) < 0.05, tf.where(angle < 0, -0.05, 0.05), angle)
                    rr.append(tfa.image.rotate(tile[None], angle, interpolation="BILINEAR")[0])
                if swap_cols:
                    rr = rr[::-1]
                rotated.append(tf.concat(rr, axis=1))
            if swap_rows:
                rotated = rotated[::-1]
            result = tf.concat(rotated, axis=0)
            result.set_shape([299, 299, 3])
            return result

        transformed.append(
            tf.map_fn(one, (images, cuts[:, copy]), dtype=tf.float32, parallel_iterations=1)
        )
    return tf.concat(transformed, axis=0)
