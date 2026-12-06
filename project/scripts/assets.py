# 中文阅读说明：数据核验及小样本准备
# 输入/输出：读取原始清单、检查文件哈希，并按明确数量建立smoke数据。
# 核对重点：smoke用于检查能否运行，不能代替正式千图结果。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Validate canonical assets and build deterministic smoke subset. No resizing."""
import argparse, csv, hashlib, json, shutil
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CKPTS = [
    "inception_v3.ckpt",
    "inception_v4.ckpt",
    "inception_resnet_v2_2016_08_30.ckpt",
    "resnet_v2_101.ckpt",
    "ens3_adv_inception_v3_rename.ckpt",
    "ens4_adv_inception_v3_rename.ckpt",
    "ens_adv_inception_resnet_v2_rename.ckpt",
]


# 逐块计算SHA256，避免为校验而把整个大文件一次读入内存。
def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--subset", type=int, default=10)
    a.add_argument("--smoke-dir", default="assets/smoke")
    a.add_argument("--data-only", action="store_true")
    args = a.parse_args()
    data = ROOT / "assets/dev_data"
    rows = list(csv.DictReader((data / "val_rs.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 1000, "Canonical run requires exactly 1000 rows"
    names = [r["filename"] for r in rows]
    assert len(set(names)) == 1000
    assert set(names) == {
        p.name for p in (data / "val_rs").iterdir() if p.is_file()
    }, "Image set must equal CSV set"
    labels = [int(r["label"]) for r in rows]
    assert (
        min(labels) >= 1 and max(labels) <= 1000
    ), "TF-Slim 1001 classes expects labels 1..1000; confirm mapping before converting"
    manifest = []
    manifest.append(
        {
            "path": (data / "val_rs.csv").relative_to(ROOT).as_posix(),
            "sha256": sha(data / "val_rs.csv"),
        }
    )
    if (data / "source_mapping.json").is_file():
        manifest.append(
            {
                "path": (data / "source_mapping.json").relative_to(ROOT).as_posix(),
                "sha256": sha(data / "source_mapping.json"),
            }
        )
    for r in sorted(rows, key=lambda r: r["filename"]):
        p = data / "val_rs" / r["filename"]
        assert p.name == r["filename"] and p.suffix.lower() == ".png"
        with Image.open(p) as im:
            assert im.format == "PNG" and im.size == (299, 299) and im.mode == "RGB", str(p)
            im.verify()
        manifest.append(
            {"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p), "label": int(r["label"])}
        )
    if not args.data_only:
        extra = (
            ["adv_inception_v3_rename.ckpt"]
            if (ROOT / "assets/models/adv_inception_v3_rename.ckpt.index").exists()
            else []
        )
        for n in CKPTS + extra:
            p = ROOT / "assets/models" / n
            files = [p] if p.is_file() else sorted(p.parent.glob(n + ".*"))
            assert files and (p.is_file() or Path(str(p) + ".index").is_file()), (
                "Missing checkpoint " + n
            )
            assert p.is_file() or list(p.parent.glob(n + ".data-*")), "Missing checkpoint data " + n
            for f in files:
                manifest.append({"path": f.relative_to(ROOT).as_posix(), "sha256": sha(f)})
    assert 0 < args.subset <= 1000
    small = ROOT / args.smoke_dir
    small.mkdir(parents=True, exist_ok=True)
    selected = sorted(rows, key=lambda r: r["filename"])[: args.subset]
    (small / "val_rs").mkdir(exist_ok=True)
    existing = {p.name for p in (small / "val_rs").iterdir() if p.is_file()}
    assert not existing or existing == {
        r["filename"] for r in selected
    }, "Smoke selection differs; preserve it and choose another directory"
    with (small / "val_rs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "label"])
        w.writeheader()
        for r in selected:
            w.writerow({k: r[k] for k in ["filename", "label"]})
            src = data / "val_rs" / r["filename"]
            dst = small / "val_rs" / r["filename"]
            if dst.exists():
                assert sha(src) == sha(dst), "Smoke contents differ: " + str(dst)
            else:
                shutil.copy2(src, dst)
    (ROOT / "assets/manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (ROOT / "assets/summary.json").write_text(
        json.dumps(
            dict(
                n_images=len(rows),
                n_unique_labels=len(set(labels)),
                label_min=min(labels),
                label_max=max(labels),
                shape=[299, 299, 3],
                format="PNG",
                manifest_entries=len(manifest),
                smoke_images=args.subset,
            ),
            indent=2,
        )
    )
    print("Validated assets; unique labels:", len(set(labels)), "; smoke images:", args.subset)


if __name__ == "__main__":
    main()
