# 中文阅读说明：分段资源下载
# 输入/输出：按字节范围获取大文件并核对最终完整性。
# 核对重点：重试和续传只处理网络故障，不能跳过校验。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Accelerate one large public checkpoint using independent, validated Range requests."""
import argparse, concurrent.futures, json, shutil, tempfile, time
from pathlib import Path
import requests
from download_assets import ROOT, digest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    assert 1 <= a.workers <= 16
    item = next(
        x
        for x in json.loads((ROOT / "configs/remote_assets.json").read_text())["files"]
        if x["kind"] == "models" and x["path"] == a.path
    )
    target = ROOT / "downloads/models" / a.path
    partial = target.with_name(target.name + ".partial")
    params = dict(id=item["id"], export="download", confirm="t")
    url = "https://drive.usercontent.google.com/download"
    r = requests.get(url, params=params, headers={"Range": "bytes=0-0"}, timeout=(15, 60))
    r.raise_for_status()
    assert r.status_code == 206
    total = int(r.headers["Content-Range"].split("/")[-1])
    start = partial.stat().st_size if partial.exists() else 0
    assert start <= total
    with tempfile.TemporaryDirectory(prefix="segments_", dir=str(ROOT / "downloads")) as folder:

        def fetch(bounds):
            lo, hi = bounds
            file = Path(folder) / str(lo)
            for retry in range(5):
                try:
                    with requests.get(
                        url,
                        params=params,
                        headers={"Range": "bytes=%d-%d" % (lo, hi)},
                        timeout=(15, 90),
                    ) as response:
                        response.raise_for_status()
                        assert response.status_code == 206
                        assert response.headers["Content-Range"] == "bytes %d-%d/%d" % (
                            lo,
                            hi,
                            total,
                        )
                        content = response.content
                        assert len(content) == hi - lo + 1
                        file.write_bytes(content)
                    return file
                except Exception:
                    if retry == 4:
                        raise
                    time.sleep(2 * (retry + 1))

        ranges = [
            (lo, min(lo + 8 * 1024 * 1024, total) - 1)
            for lo in range(start, total, 8 * 1024 * 1024)
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            future = [pool.submit(fetch, b) for b in ranges]
            for i, f in enumerate(concurrent.futures.as_completed(future), 1):
                f.result()
                print("Downloaded segment", i, "/", len(ranges), flush=True)
        with partial.open("ab") as out:
            for lo, _ in ranges:
                with (Path(folder) / str(lo)).open("rb") as src:
                    shutil.copyfileobj(src, out)
    assert partial.stat().st_size == total
    partial.replace(target)
    meta = dict(
        kind="models",
        path=a.path,
        id=item["id"],
        bytes=total,
        sha256=digest(target),
        url="https://drive.google.com/file/d/" + item["id"] + "/view",
    )
    target.with_name(target.name + ".download.json").write_text(json.dumps(meta, indent=2))
    print("Completed", a.path, total, flush=True)


if __name__ == "__main__":
    main()
