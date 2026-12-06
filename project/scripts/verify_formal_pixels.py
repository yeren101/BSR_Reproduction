# 中文阅读说明：正式对抗PNG的像素核验
# 输入/输出：按同名原图逐像素检查uint8域L∞扰动。
# 核对重点：此核验独立于ASR，不因模型错分就放宽ε约束。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Independently decode all imported COMPLETE formal-run PNGs; retain evidence."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=ROOT.parent / "run/runs")
    p.add_argument("--output", type=Path, default=ROOT / "results/formal_pixel_audit.json")
    a = p.parse_args()
    rows = sorted(
        csv.DictReader((ROOT / "assets/dev_data/val_rs.csv").open()), key=lambda r: r["filename"]
    )
    assert len(rows) == 1000
    names = {r["filename"] for r in rows}
    clean = {
        r["filename"]: np.asarray(
            Image.open(ROOT / "assets/dev_data/val_rs" / r["filename"]).convert("RGB")
        ).astype("int16")
        for r in rows
    }
    report = []
    for run in sorted(a.runs.glob("full_*")):
        if not (run / "COMPLETE").is_file():
            continue
        files = list((run / "adversarial").glob("*.png"))
        assert {f.name for f in files} == names, str(run)
        max_linf = 0
        digests = []
        for file in sorted(files):
            with Image.open(file) as image:
                assert image.mode == "RGB" and image.size == (299, 299), str(file)
                value = np.asarray(image).astype("int16")
            distance = int(np.max(np.abs(value - clean[file.name])))
            assert distance <= 16, str(file)
            max_linf = max(max_linf, distance)
            digests.append(
                dict(
                    filename=file.name,
                    linf_uint8=distance,
                    sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                )
            )
        report.append(dict(run=run.name, n=1000, max_linf_uint8=max_linf, images=digests))
        print("Verified", run.name, flush=True)
    if not report:
        raise ValueError("No completed formal runs found")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(
        json.dumps(
            dict(
                verified_runs=len(report),
                verified_images=1000 * len(report),
                epsilon_uint8=16,
                records=report,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Verified PNGs:", 1000 * len(report))


if __name__ == "__main__":
    main()
