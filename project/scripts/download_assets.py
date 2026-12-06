# 中文阅读说明：论文数据和分类器下载
# 输入/输出：按资源清单下载文件并校验哈希。
# 核对重点：下载中间文件不能当成完整权重；不会启动攻击。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Download the exact public Drive file IDs, with bounded requests and byte-range resume.

Install requests in a separate download environment; no Google credentials are needed.
An interrupted file is kept as .partial and is never treated as a completed asset.
"""
import argparse, concurrent.futures, hashlib, json, time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def download(item):
    rel = Path(item["path"])
    assert not rel.is_absolute() and ".." not in rel.parts
    target = ROOT / "downloads" / item["kind"] / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    record = target.with_name(target.name + ".download.json")
    if target.is_file() and record.is_file():
        meta = json.loads(record.read_text())
        if target.stat().st_size == meta["bytes"] and digest(target) == meta["sha256"]:
            return meta
    partial = target.with_name(target.name + ".partial")
    url = "https://drive.usercontent.google.com/download"
    session = requests.Session()
    total = None
    while total is None or partial.stat().st_size < total:
        start = partial.stat().st_size if partial.exists() else 0
        for attempt in range(5):
            try:
                with session.get(
                    url,
                    params=dict(id=item["id"], export="download", confirm="t"),
                    headers={"Range": "bytes=%d-%d" % (start, start + 8 * 1024 * 1024 - 1)},
                    timeout=(15, 60),
                ) as r:
                    if r.status_code == 416 and r.headers.get("Content-Range") == "bytes */" + str(
                        start
                    ):
                        total = start
                        break
                    r.raise_for_status()
                    if "text/html" in r.headers.get("Content-Type", ""):
                        raise RuntimeError(
                            "Drive returned HTML (quota, confirmation or access error)"
                        )
                    content = r.content
                    if r.status_code == 206:
                        cr = r.headers["Content-Range"]
                        bounds, size = cr.split(" ")[1].split("/")
                        lo, hi = map(int, bounds.split("-"))
                        total = int(size)
                        assert (
                            lo == start and len(content) == hi - lo + 1
                        ), "Unexpected Range response"
                        with partial.open("ab") as f:
                            f.write(content)
                    elif r.status_code == 200:
                        if start:
                            raise RuntimeError("Server ignored resume Range; partial file retained")
                        total = int(r.headers.get("Content-Length", len(content)))
                        assert len(content) == total
                        partial.write_bytes(content)
                    else:
                        raise RuntimeError("Unexpected HTTP status " + str(r.status_code))
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
    assert partial.stat().st_size == total
    # Existing unverified files are replaced only after the complete download is available.
    partial.replace(target)
    meta = dict(
        kind=item["kind"],
        path=item["path"],
        id=item["id"],
        bytes=total,
        sha256=digest(target),
        url="https://drive.google.com/file/d/" + item["id"] + "/view",
    )
    record.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["all", "data", "models"], default="all")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    assert 1 <= a.workers <= 16
    listing = json.loads((ROOT / "configs/remote_assets.json").read_text())
    files = [i for i in listing["files"] if a.kind == "all" or i["kind"] == a.kind]
    results = []
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(download, x): x for x in files}
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                results.append(f.result())
            except Exception as e:
                failed.append(dict(file=futs[f], error=str(e)))
                print("FAILED", futs[f]["path"], str(e), flush=True)
            if i % 25 == 0 or i == len(files):
                print("Completed %d/%d; failed=%d" % (i, len(files), len(failed)), flush=True)
    out = ROOT / "downloads"
    out.mkdir(exist_ok=True)
    (out / ("download_report_" + a.kind + ".json")).write_text(
        json.dumps(dict(completed=results, failed=failed), indent=2)
    )
    if failed:
        raise SystemExit("Incomplete downloads: rerun the same command to resume")


if __name__ == "__main__":
    main()
