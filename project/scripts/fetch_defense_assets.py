# 中文阅读说明：防御权重下载
# 输入/输出：从已记录的作者来源取得HGD、NRP等权重。
# 核对重点：只下载资源，防御评测需要相应环境和分类器。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Fetch verified author-linked defense artifacts; validate every HTTP byte range."""
import argparse, concurrent.futures, hashlib, json, time, zipfile
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]


# 逐块计算SHA256，避免为校验而把整个大文件一次读入内存。
def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def fetch(item, workers=8):
    out = ROOT / "assets/defenses" / item["file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = out.with_name(out.name + ".download.json")
    if out.exists() and meta.exists() and sha(out) == json.loads(meta.read_text())["sha256"]:
        return str(out)
    response = requests.get(item["url"], headers={"Range": "bytes=0-0"}, timeout=(15, 60))
    response.raise_for_status()
    assert response.status_code == 206, "Source must support validated ranges"
    total = int(response.headers["Content-Range"].split("/")[-1])
    parts = out.with_name(out.name + ".segments")
    parts.mkdir(exist_ok=True)
    step = 8 * 1024 * 1024
    ranges = [(lo, min(lo + step, total) - 1) for lo in range(0, total, step)]

    def get(bounds):
        lo, hi = bounds
        p = parts / str(lo)
        if p.exists() and p.stat().st_size == hi - lo + 1:
            return
        for retry in range(5):
            try:
                r = requests.get(
                    item["url"], headers={"Range": "bytes=%d-%d" % (lo, hi)}, timeout=(15, 90)
                )
                r.raise_for_status()
                assert r.status_code == 206 and r.headers["Content-Range"] == "bytes %d-%d/%d" % (
                    lo,
                    hi,
                    total,
                )
                assert len(r.content) == hi - lo + 1
                p.write_bytes(r.content)
                return
            except Exception:
                if retry == 4:
                    raise
                time.sleep(2 * (retry + 1))

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(get, ranges))
    partial = out.with_name(out.name + ".partial")
    with partial.open("wb") as f:
        for lo, _ in ranges:
            with (parts / str(lo)).open("rb") as src:
                for b in iter(lambda: src.read(8 * 1024 * 1024), b""):
                    f.write(b)
    assert partial.stat().st_size == total
    partial.replace(out)
    meta.write_text(json.dumps(dict(item, bytes=total, sha256=sha(out)), indent=2))
    for p in parts.iterdir():
        p.unlink()
    parts.rmdir()
    return str(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    items = json.loads((ROOT / "configs/defense_assets.json").read_text())
    failures = []
    for item in items:
        try:
            print("Downloaded", fetch(item, a.workers), flush=True)
        except Exception as e:
            failures.append(dict(item=item, error=str(e)))
            print("FAILED", item["name"], str(e), flush=True)
    (ROOT / "assets/defenses/download_failures.json").write_text(json.dumps(failures, indent=2))
    archive = ROOT / "assets/defenses/nrp/pretrained_purifiers.zip"
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                if Path(member.filename).name in ["NRP.pth", "NRP_resG.pth"]:
                    target = archive.parent / Path(member.filename).name
                    if not target.exists():
                        target.write_bytes(z.read(member))
    if failures:
        raise SystemExit(
            "Some author artifacts could not be downloaded; see download_failures.json"
        )


if __name__ == "__main__":
    main()
