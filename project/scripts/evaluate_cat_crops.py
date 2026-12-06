# 中文阅读说明：猫主体裁切诊断
# 输入/输出：比较指定开发样本上的主体框与分块位置。
# 核对重点：该开发诊断不属于100张新生成配对实验的正式ASR。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Measure landmark retention and clean-image classification on the five cat classes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ("original", "center", "face")
SIDE = 192


def square(cx, cy, width, height):
    left = min(max(round(cx - SIDE / 2), 0), width - SIDE)
    top = min(max(round(cy - SIDE / 2), 0), height - SIDE)
    return left, top, left + SIDE, top + SIDE


def inside(point, box):
    x, y = point
    left, top, right, bottom = box
    return left <= x < right and top <= y < bottom


def clean_predictions(views):
    from clean_baseline import measure

    return measure("inception_v3", np.stack(views), batch=5, threads=6)


def saved_grids(points_by_name):
    folder = ROOT / "samples/adaptive_cat_v2"
    rows = []
    if not folder.is_dir():
        return rows
    for policy in ("random_control", "subject", "features"):
        for source in json.loads((folder / policy / "cut_records.json").read_text()):
            pts = points_by_name[source["filename"]]
            x, y = source["cut_x"], source["cut_y"]
            quadrants = {k: int(px >= x) + 2 * int(py >= y) for k, (px, py) in pts.items()}
            face_ids = [quadrants[k] for k in ("left_eye", "right_eye", "nose")]
            rows.append(
                dict(
                    filename=source["filename"],
                    policy=policy,
                    copy=source["copy"],
                    cut_xy=[x, y],
                    max_cam_mass=source["max_block_mass"],
                    landmark_quadrants=quadrants,
                    occupied_quadrants=len(set(quadrants.values())),
                    eyes_and_nose_together=len(set(face_ids)) == 1,
                )
            )
    return rows


def grid_reference(points_by_name):
    # The saved random_control uses two independent uniform inclusive cuts.
    cuts = np.arange(8, 292)
    total = int(cuts.size**2)
    rows = []
    for name, landmarks in points_by_name.items():
        row = {"filename": name}
        for group, keys in (
            ("face_three", ("left_eye", "right_eye", "nose")),
            ("all_five", tuple(landmarks)),
        ):
            xs, ys = zip(*(landmarks[k] for k in keys))
            # A point on a cut belongs to the right or lower block.
            keep_x = (cuts <= min(xs)) | (cuts > max(xs))
            keep_y = (cuts <= min(ys)) | (cuts > max(ys))
            row[group + "_together"] = int(keep_x.sum() * keep_y.sum())
        rows.append(row)
    return dict(
        cuts_per_image=total,
        cut_range_xy_inclusive=[8, 291],
        images=rows,
        grids_total=total * len(rows),
        face_three_together=sum(r["face_three_together"] for r in rows),
        all_five_together=sum(r["all_five_together"] for r in rows),
    )


def cam_reference(grids):
    if not grids:
        return None
    (name,) = {row["filename"] for row in grids}
    source = ROOT / "validation/extended_v2/cat_cache/heatmaps" / Path(name).with_suffix(".npy")
    if not source.is_file():
        return None
    heat = np.load(source, allow_pickle=False).astype(np.float64)
    if heat.shape != (299, 299) or not np.isfinite(heat).all() or heat.min() < 0 or heat.sum() <= 0:
        raise ValueError("Invalid saved cat heatmap: " + str(source))
    # Integral image gives all four quadrant masses for each of the possible cuts.
    prefix = np.pad((heat / heat.sum()).cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    cuts = np.arange(8, 292)
    top_left = prefix[np.ix_(cuts, cuts)]
    top = prefix[cuts, -1][:, None]
    left = prefix[-1, cuts][None, :]
    largest = np.maximum.reduce(
        (top_left, top - top_left, left - top_left, 1 - top - left + top_left)
    )
    for row in grids:
        x, y = row["cut_xy"]
        if not np.isclose(largest[y - 8, x - 8], row["max_cam_mass"], rtol=0, atol=1e-6):
            raise ValueError("Saved crop and heatmap disagree")
    return dict(
        filename=name,
        grids_total=int(largest.size),
        mass_above_80=int((largest > 0.8).sum()),
        median_max_mass=float(np.median(largest)),
        heatmap_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/cat_crop_check")
    args = parser.parse_args()
    data = ROOT / "assets/dev_data"
    ann = json.loads((ROOT / "configs/cat_landmarks.json").read_text())
    points_by_name = ann["points_xy"]
    with (data / "val_rs.csv").open(newline="") as stream:
        cohort = {
            r["filename"]: int(r["label"])
            for r in csv.DictReader(stream)
            if int(r["label"]) in ann["cohort_labels"]
        }
    if set(cohort) != set(points_by_name):
        raise ValueError("Landmark records must cover every cat image in this cohort")
    required = {"left_eye", "right_eye", "left_ear", "right_ear", "nose"}
    for name, marks in points_by_name.items():
        if set(marks) != required or not all(inside(p, (0, 0, 299, 299)) for p in marks.values()):
            raise ValueError("Invalid landmarks: " + name)

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalcatface.xml"
    # OpenCV 4.5 on Windows cannot open some Unicode paths directly.
    storage = cv2.FileStorage(
        cascade_path.read_text(encoding="utf-8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY
    )
    cascade = cv2.CascadeClassifier()
    try:
        if not cascade.read(storage.getFirstTopLevelNode()):
            raise ValueError("Cannot read OpenCV cat face cascade")
    finally:
        storage.release()
    views, rows = [], []
    preview = Image.new("RGB", (299 * len(cohort), 327), "white")
    for index, (name, label) in enumerate(sorted(cohort.items(), key=lambda item: item[1])):
        with Image.open(data / "val_rs" / name) as src:
            im = src.convert("RGB")
        if im.size != (299, 299):
            raise ValueError("Annotations require original 299 x 299 image: " + name)
        gray = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
        detected = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(32, 32))
        boxes = sorted(
            ([int(x), int(y), int(x + w), int(y + h)] for x, y, w, h in detected),
            key=lambda b: (-(b[2] - b[0]) * (b[3] - b[1]), *b),
        )
        center = square(149.5, 149.5, *im.size)
        face = center
        if boxes:
            x0, y0, x1, y1 = boxes[0]
            face = square((x0 + x1) / 2, (y0 + y1) / 2, *im.size)
        boundaries = {"original": (0, 0, *im.size), "center": center, "face": face}
        pts = points_by_name[name]
        retained = {}
        for key in VIEWS:
            box = boundaries[key]
            retained[key] = [k for k, point in pts.items() if inside(point, box)]
            views.append(np.asarray(im.crop(box).resize(im.size, Image.BILINEAR)))
        rows.append(
            dict(
                filename=name,
                label=label,
                detected_boxes=boxes,
                fallback=not boxes,
                boxes_xyxy=boundaries,
                landmarks_retained=retained,
            )
        )
        panel = im.copy()
        pen = ImageDraw.Draw(panel)
        for box, color in ((center, "white"), (face, "#00e6eb")):
            l, t, r, b = box
            pen.rectangle((l, t, r - 1, b - 1), outline=color, width=2)
        for x, y in pts.values():
            pen.ellipse((x - 2, y - 2, x + 2, y + 2), fill="#ffe233", outline="black")
        preview.paste(panel, (index * 299, 0))
        ImageDraw.Draw(preview).text(
            (index * 299 + 4, 305),
            "%d  |  %s" % (label, "detected" if boxes else "center fallback"),
            fill="black",
        )

    pred = iter(clean_predictions(views))
    for row in rows:
        row["top1"] = {key: next(pred) for key in VIEWS}
    counts = {
        key: dict(
            landmarks_kept=sum(len(row["landmarks_retained"][key]) for row in rows),
            images_all_five=sum(len(row["landmarks_retained"][key]) == 5 for row in rows),
            top1_correct=sum(row["top1"][key] == row["label"] for row in rows),
        )
        for key in VIEWS
    }
    grids = saved_grids(points_by_name)
    report = dict(
        n=len(rows),
        landmark_count=sum(map(len, points_by_name.values())),
        crop_side=SIDE,
        detector=cascade_path.name,
        opencv_version=cv2.__version__,
        cascade_sha256=hashlib.sha256(cascade_path.read_bytes()).hexdigest(),
        detector_settings=dict(scale_factor=1.1, min_neighbors=3, min_size=[32, 32]),
        classifier="inception_v3",
        annotations=ann["coordinate_system"],
        fallback_count=sum(r["fallback"] for r in rows),
        counts=counts,
        images=rows,
        saved_tabby_grids=grids,
        uniform_grid_reference=grid_reference(points_by_name),
        tabby_cam_reference=cam_reference(grids),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "measurements.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    preview.save(args.output / "crops.png")
    print(json.dumps(dict(fallbacks=report["fallback_count"], counts=counts)))


if __name__ == "__main__":
    main()
