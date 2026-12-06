# 中文阅读说明：资源解包与目录整合
# 输入/输出：将已校验的数据和模型整理到约定目录。
# 核对重点：先验证源文件，再复制或链接，避免混入半下载文件。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Keep source files intact, create canonical PNG names without image re-encoding."""
import csv, json, shutil
from pathlib import Path
from PIL import Image
from assets import ROOT, CKPTS, sha


def copy_verified(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        assert dst.stat().st_size == src.stat().st_size and sha(dst) == sha(
            src
        ), "Conflicting file: " + str(dst)
    else:
        shutil.copy2(src, dst)


def main():
    raw = ROOT / "downloads/data"
    rows = list(csv.DictReader((raw / "val_rs.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 1000 and len({r["filename"] for r in rows}) == 1000
    dest = ROOT / "assets/dev_data"
    dest.mkdir(parents=True, exist_ok=True)
    mapping = []
    for r in rows:
        source = raw / "val_rs" / r["filename"]
        assert source.name == r["filename"]
        with Image.open(source) as im:
            assert im.format == "PNG" and im.size == (299, 299) and im.mode == "RGB", str(source)
            im.verify()
        name = source.stem + ".png"
        copy_verified(source, dest / "val_rs" / name)
        mapping.append(
            dict(
                source_filename=source.name,
                filename=name,
                label=int(r["label"]),
                sha256=sha(source),
                conversion="byte-identical copy; PNG content already present in source",
            )
        )
    with (dest / "val_rs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "label"])
        w.writeheader()
        w.writerows({k: r[k] for k in ["filename", "label"]} for r in mapping)
    (dest / "source_mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    # Include the extra adversarially trained Inc-v3 checkpoint from the linked folder.
    for prefix in CKPTS + ["adv_inception_v3_rename.ckpt"]:
        src = ROOT / "downloads/models" / prefix
        files = [src] if src.is_file() else sorted(src.parent.glob(prefix + ".*"))
        files = [p for p in files if not p.name.endswith((".json", ".partial", ".part"))]
        assert files and (src.is_file() or Path(str(src) + ".index").is_file()), "Missing " + prefix
        for f in files:
            copy_verified(f, ROOT / "assets/models" / f.name)
    print("Integrated", len(mapping), "byte-identical PNGs and eight model checkpoints")


if __name__ == "__main__":
    main()
