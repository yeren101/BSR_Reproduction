# 中文阅读说明：生成、识别、分割和三组配对数据
# 输入/输出：按stage分别运行SDXL、GroundingDINO和SAM2，保存图像、检测记录和审核清单。
# 核对重点：每组100张需--count 100；类别和背景语义仍需人工审阅。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""New subjects -> grounded masks -> matched contexts -> detected recentering.

Run stages in separate processes so SDXL and segmentation do not coexist on GPU.
All inference after prepare_paired_models.py uses local files only.
"""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from paired_geometry import ROOT, sha, fingerprint, place, compose, make_plan, load_protocol


# 给每张图保存来源和哈希；配方不一致时保留历史，避免静默覆盖。
def save_checked(image, path, identity, replace=False):
    meta = path.parent / ".provenance" / (path.stem + ".json")
    if path.exists():
        if not meta.exists():
            raise ValueError("Missing provenance: " + str(path))
        record = json.loads(meta.read_text())
        if record["identity"] == identity and record["sha256"] == sha(path):
            return
        if not replace or image is None:
            raise ValueError("Changed image or recipe: " + str(path))
        history = path.parent / ".history" / str(time.time_ns())
        history.mkdir(parents=True)
        path.rename(history / path.name)
        meta.rename(history / meta.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(dict(identity=identity, sha256=sha(path)), indent=2))


# GroundingDINO负责文字类别定位，SAM2负责根据检测框分割主体。
class Segmenter:
    def __init__(self, models, device):
        import torch
        from transformers import AutoConfig, AutoProcessor, AutoModelForZeroShotObjectDetection

        sys.path.insert(0, str(models / "sam2_source"))
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(models / "grounding", local_files_only=True)
        detector_config = AutoConfig.from_pretrained(models / "grounding", local_files_only=True)
        detector_config.disable_custom_kernels = True
        self.detector = (
            AutoModelForZeroShotObjectDetection.from_pretrained(
                models / "grounding", config=detector_config, local_files_only=True
            )
            .to(device)
            .eval()
        )
        cfg = json.loads((ROOT / "configs/paired_bsr/protocol.json").read_text())["models"]["sam2"]
        self.sam = SAM2ImagePredictor(
            build_sam2(
                cfg["config"],
                str(models / "sam2" / cfg["checkpoint"]),
                device=device,
                apply_postprocessing=False,
            )
        )

    # 检测后NMS须剩一个主体，再选SAM质量最高的掩码，并检查面积与边缘。
    def mask(self, image, category):
        from torchvision.ops import nms

        torch = self.torch
        inputs = self.processor(images=image, text=category.lower() + ".", return_tensors="pt").to(
            self.device
        )
        with torch.inference_mode():
            outputs = self.detector(**inputs)
            result = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=0.35,
                text_threshold=0.25,
                target_sizes=[image.size[::-1]],
            )[0]
            boxes = result["boxes"]
            scores = result["scores"]
            keep = nms(boxes, scores, 0.5)
            if len(keep) != 1:
                raise ValueError("Expected one subject after NMS; found " + str(len(keep)))
            box = boxes[keep[0]].cpu().numpy()
            self.sam.set_image(np.asarray(image.convert("RGB")))
            masks, quality, _ = self.sam.predict(box=box, multimask_output=True)
        mask = masks[int(np.argmax(quality))].astype(bool)
        ratio = float(mask.mean())
        if not 0.005 < ratio < 0.95:
            raise ValueError("Implausible mask area " + str(ratio))
        y, x = np.where(mask)
        return mask, dict(
            detector_box=box.tolist(),
            detector_score=float(scores[keep[0]]),
            sam_quality=float(np.max(quality)),
            area_fraction=ratio,
            mask_bbox=[int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)],
            touches_border=bool(
                x.min() == 0
                or y.min() == 0
                or x.max() == image.width - 1
                or y.max() == image.height - 1
            ),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=[
            "plan",
            "generate",
            "extract",
            "select",
            "compose",
            "recenter",
            "review",
            "approve",
        ],
    )
    p.add_argument("--count", type=int, choices=[100, 500, 1000], default=1000)
    p.add_argument("--root")
    p.add_argument("--models", default=str(ROOT / "models/paired_subjects"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--attempt", type=int)
    p.add_argument("--ids", nargs="+")
    p.add_argument("--replace", action="store_true")
    p.add_argument("--reviewer")
    p.add_argument("--confirm-all-reviewed", action="store_true")
    a = p.parse_args()
    base = Path(a.root) if a.root else ROOT / ("assets/paired_bsr_%d" % a.count)
    base.mkdir(parents=True, exist_ok=True)
    models = Path(a.models)
    cfg = load_protocol(a.count)
    plan = make_plan(cfg)
    planfile = base / "plan.json"
    document = dict(protocol=cfg, rows=plan)
    if planfile.exists() and json.loads(planfile.read_text()) != document:
        raise ValueError("Plan changed: choose new root")
    if not planfile.exists():
        planfile.write_text(json.dumps(document, indent=2))
    selected = [r for r in plan if not a.ids or r["id"] in a.ids]
    if a.ids and set(a.ids) - {r["id"] for r in selected}:
        raise ValueError("Unknown ids")
    selection = (
        json.loads((base / "selection.json").read_text())
        if (base / "selection.json").exists()
        else {}
    )

    def raw(row, kind, attempt):
        return base / "raw" / ("%s_%s_a%d.png" % (row["id"], kind, attempt))

    def cut(row):
        return base / "cutouts" / ("%s_a%d.png" % (row["id"], selection.get(row["id"], 0)))

    if a.stage == "plan":
        print("%d new subjects; %d per quadrant; plan:" % (cfg["n"], cfg["per_quadrant"]), planfile)
        return
    if a.stage == "select":
        if not a.ids or a.attempt is None:
            raise SystemExit("select requires explicit --ids and --attempt")
        for r in selected:
            path = base / "cutouts" / ("%s_a%d.png" % (r["id"], a.attempt))
            if not path.exists():
                raise ValueError("Extract this candidate first: " + str(path))
            selection[r["id"]] = a.attempt
        (base / "selection.json").write_text(json.dumps(selection, indent=2))
        if (base / "APPROVED.json").exists():
            (base / "APPROVED.json").rename(
                base / ("APPROVED_obsolete_" + str(time.time_ns()) + ".json")
            )
        print(
            "Selection updated. Re-compose and re-center selected ids with --replace; review again."
        )
        return
    # 每个主体和背景分别生成。prompt只能提出约束，最终语义质量还需人工审核。
    if a.stage == "generate":
        import torch
        from diffusers import AutoPipelineForText2Image

        dtype = torch.float16 if a.device == "cuda" else torch.float32
        pipe = AutoPipelineForText2Image.from_pretrained(
            models / "generation", torch_dtype=dtype, variant="fp16", local_files_only=True
        )
        if a.device == "cuda":
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(a.device)
        for r in selected:
            attempt = a.attempt if a.attempt is not None else selection.get(r["id"], 0)
            for kind in ["subject", "background"]:
                seed = r["seed"] + attempt * 10000019 + (1 if kind == "background" else 0)
                identity = dict(
                    prompt=r[kind + "_prompt"],
                    seed=seed,
                    model=cfg["models"]["generation"],
                    steps=4,
                    guidance=0.0,
                )
                path = raw(r, kind, attempt)
                if path.exists():
                    save_checked(None, path, identity)
                    continue
                image = pipe(
                    prompt=identity["prompt"],
                    num_inference_steps=4,
                    guidance_scale=0.0,
                    height=512,
                    width=512,
                    generator=torch.Generator("cpu").manual_seed(seed),
                ).images[0]
                save_checked(image.convert("RGB"), path, identity)
                print("generated", r["id"], kind, flush=True)
        return
    # 分割与生成分进程运行，避免SDXL和分割网络同时占满GPU。
    if a.stage in ["extract", "recenter"]:
        segmenter = Segmenter(models, a.device)
        failures = []
        for r in selected:
            attempt = a.attempt if a.attempt is not None else selection.get(r["id"], 0)
            try:
                if a.stage == "extract":
                    source = raw(r, "subject", attempt)
                    image = Image.open(source).convert("RGB")
                    identity = dict(
                        source_sha256=sha(source),
                        models={k: cfg["models"][k] for k in ["grounding", "sam2"]},
                    )
                    dest = base / "cutouts" / ("%s_a%d.png" % (r["id"], attempt))
                    if dest.exists():
                        save_checked(None, dest, identity)
                        continue
                    mask, record = segmenter.mask(image, r["category"])
                    rgba = np.dstack([np.asarray(image), mask.astype("uint8") * 255])
                    save_checked(Image.fromarray(rgba), dest, identity)
                    dest.with_suffix(".detection.json").write_text(json.dumps(record, indent=2))
                else:
                    source = base / "exp1_white_quadrant/val_rs" / r["filename"]
                    image = Image.open(source).convert("RGB")
                    identity = dict(
                        source_sha256=sha(source),
                        fraction=cfg["centered_long_side_fraction"],
                        models={k: cfg["models"][k] for k in ["grounding", "sam2"]},
                    )
                    dest = base / "exp2_white_center/val_rs" / r["filename"]
                    if dest.exists() and not a.replace:
                        save_checked(None, dest, identity)
                        continue
                    mask, record = segmenter.mask(image, r["category"])
                    # 实验2用已知合成掩码核对重新检测结果，IoU不足0.9则拒绝该样本。
                    truth = np.asarray(Image.open(base / "masks" / r["filename"])) > 127
                    record["mask_iou_to_composite_truth"] = float(
                        (mask & truth).sum() / max(1, (mask | truth).sum())
                    )
                    if record["mask_iou_to_composite_truth"] < 0.9:
                        raise ValueError(
                            "Recenter segmentation IoU below .9; review this candidate"
                        )
                    rgba = Image.fromarray(
                        np.dstack([np.asarray(image), mask.astype("uint8") * 255])
                    )
                    foreground, center_mask, box = place(
                        rgba, (0.5, 0.5), cfg["centered_long_side_fraction"]
                    )
                    save_checked(
                        compose(foreground, center_mask, Image.new("RGB", (299, 299), "white")),
                        dest,
                        identity,
                        replace=a.replace,
                    )
                    record.update(
                        centered_box=box, area_fraction_centered=float(center_mask.mean())
                    )
                    (base / "recenter_records").mkdir(exist_ok=True)
                    (base / "recenter_records" / (r["id"] + ".json")).write_text(
                        json.dumps(record, indent=2)
                    )
                print(a.stage, r["id"], flush=True)
            except Exception as error:
                failures.append(dict(id=r["id"], error=str(error)))
                print("FAILED", r["id"], error, flush=True)
        (base / (a.stage + "_failures.json")).write_text(json.dumps(failures, indent=2))
        if failures:
            raise SystemExit(
                "Candidates need review/regeneration; see " + a.stage + "_failures.json"
            )
        return
    # 实验1白底与实验3相关背景共享同一前景RGB和位置，保证只比较背景变化。
    if a.stage == "compose":
        for r in selected:
            foreground, mask, box = place(
                Image.open(cut(r)), r["center"], cfg["offcenter_long_side_fraction"]
            )
            background = raw(r, "background", selection.get(r["id"], 0))
            identity = dict(
                cutout_sha256=sha(cut(r)),
                background_sha256=sha(background),
                box=box,
                protocol=fingerprint(cfg),
            )
            white = compose(foreground, mask, Image.new("RGB", (299, 299), "white"))
            context = compose(foreground, mask, Image.open(background))
            assert np.array_equal(np.asarray(white)[mask], np.asarray(context)[mask])
            for name, image in [("exp1_white_quadrant", white), ("exp3_context_quadrant", context)]:
                save_checked(
                    image, base / name / "val_rs" / r["filename"], identity, replace=a.replace
                )
            (base / "masks").mkdir(exist_ok=True)
            Image.fromarray(mask.astype("uint8") * 255).save(base / "masks" / r["filename"])
        for exp in ["exp1_white_quadrant", "exp2_white_center", "exp3_context_quadrant"]:
            folder = base / exp
            folder.mkdir(exist_ok=True)
            with (folder / "val_rs.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["filename", "label"])
                writer.writerows((r["filename"], r["label"]) for r in plan)
        print("Paired composites saved. Next: recenter, then review.")
        return
    # 每页包含20个主体的三组图，100张模式共5页；此阶段只生成审核材料。
    if a.stage == "review":
        gallery = base / "review"
        gallery.mkdir(exist_ok=True)
        for start in range(0, len(plan), 20):
            board = Image.new("RGB", (3 * 200, min(20, len(plan) - start) * 220), "#dddddd")
            draw = ImageDraw.Draw(board)
            for i, r in enumerate(plan[start : start + 20]):
                for j, exp in enumerate(
                    ["exp1_white_quadrant", "exp2_white_center", "exp3_context_quadrant"]
                ):
                    path = base / exp / "val_rs" / r["filename"]
                    if path.exists():
                        board.paste(Image.open(path).resize((200, 200)), (j * 200, i * 220))
                draw.text((0, i * 220 + 201), r["id"] + " " + r["category"], fill="black")
            board.save(gallery / ("sheet_%03d.jpg" % (start // 20)), quality=90)
        sheets = (len(plan) + 19) // 20
        (gallery / "index.html").write_text(
            '<meta charset="utf-8"><h1>Exp1 | Exp2 | Exp3</h1>'
            + "".join('<p><img src="sheet_%03d.jpg"></p>' % i for i in range(sheets))
        )
        print("Review all %d sheets:" % sheets, gallery / "index.html")
        return
    # 只有用户实际检查全部图像后才运行approve，审核文件冻结之后用于攻击的数据哈希。
    if a.stage == "approve":
        if not a.reviewer or not a.confirm_all_reviewed:
            raise SystemExit(
                "Review all images, then supply --reviewer NAME --confirm-all-reviewed"
            )
        files = []
        subject_hashes = []
        for r in plan:
            subject_hashes.append(sha(cut(r)))
            paths = [
                base / exp / "val_rs" / r["filename"]
                for exp in ["exp1_white_quadrant", "exp2_white_center", "exp3_context_quadrant"]
            ]
            arrays = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
            mask = np.asarray(Image.open(base / "masks" / r["filename"])) > 127
            if any(x.shape != (299, 299, 3) for x in arrays):
                raise ValueError("Wrong size")
            if not np.array_equal(arrays[0][mask], arrays[2][mask]):
                raise ValueError("Foreground mismatch")
            if not np.all(arrays[0][~mask] == 255):
                raise ValueError("Exp1 background not white")
            files.extend(dict(path=p.relative_to(base).as_posix(), sha256=sha(p)) for p in paths)
        if len(set(subject_hashes)) != cfg["n"]:
            raise ValueError("Duplicate cutouts: regenerate repeated subjects")
        for exp in ["exp1_white_quadrant", "exp2_white_center", "exp3_context_quadrant"]:
            p = base / exp / "val_rs.csv"
            files.append(dict(path=p.relative_to(base).as_posix(), sha256=sha(p)))
        (base / "APPROVED.json").write_text(
            json.dumps(
                dict(
                    reviewer=a.reviewer,
                    confirmation="subject category, completeness, single object, context relevance and centering visually reviewed",
                    plan_sha256=sha(planfile),
                    files=files,
                ),
                indent=2,
            )
        )
        print("Approved %d matched triples." % cfg["n"])


if __name__ == "__main__":
    main()
