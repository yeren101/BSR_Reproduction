# 中文阅读说明：在本地准备生成与分割模型
# 输入/输出：读取固定版本的模型资源，分段下载以供传往服务器。
# 核对重点：与实际攻击的四个TF分类器权重分开管理。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Resumable HTTP ranges; verify pinned HF LFS hashes before packaging."""
import concurrent.futures, fnmatch, hashlib, io, json, shutil, time, urllib.request, zipfile
from pathlib import Path
from paired_geometry import ROOT, sha

OUT = ROOT / "models/paired_subjects"
CACHE = ROOT.parent / "BSR_deployment/paired_model_chunks"


def get(url):
    return json.load(urllib.request.urlopen(url, timeout=60))


def fetch(entry):
    path = OUT / entry["path"]
    path.parent.mkdir(parents=True, exist_ok=True)

    def valid(p):
        if not p.exists() or p.stat().st_size != entry["size"]:
            return False
        if entry.get("sha256"):
            return sha(p) == entry["sha256"]
        return (
            hashlib.sha1(("blob %d\0" % entry["size"]).encode() + p.read_bytes()).hexdigest()
            == entry["blob_id"]
        )

    if valid(path):
        return entry
    if entry["size"] > 8 * 1024 * 1024:
        block = 8 * 1024 * 1024
        cache = CACHE / hashlib.sha256(entry["path"].encode()).hexdigest()
        cache.mkdir(parents=True, exist_ok=True)

        def resolve():
            with urllib.request.urlopen(
                urllib.request.Request(
                    entry["url"] + "?download=true&bsr=" + str(time.time_ns()), method="HEAD"
                ),
                timeout=60,
            ) as response:
                return response.url

        direct = resolve()

        def chunk(i):
            start = i * block
            end = min(start + block, entry["size"]) - 1
            p = cache / str(i)
            if p.exists() and p.stat().st_size == end - start + 1:
                return p
            for attempt in range(6):
                try:
                    url = direct if attempt < 2 else resolve()
                    request = urllib.request.Request(
                        url, headers={"Range": "bytes=%d-%d" % (start, end)}
                    )
                    with urllib.request.urlopen(request, timeout=90) as r:
                        if r.status != 206 or r.headers.get("Content-Range") != "bytes %d-%d/%d" % (
                            start,
                            end,
                            entry["size"],
                        ):
                            raise ValueError("Invalid range response")
                        data = r.read()
                    if len(data) != end - start + 1:
                        raise ValueError("Truncated chunk")
                    p.write_bytes(data)
                    if i % 16 == 0:
                        print("Range", entry["path"], i, flush=True)
                    return p
                except Exception:
                    if attempt == 5:
                        raise
                    time.sleep(1 + attempt)

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
            parts = list(pool.map(chunk, range((entry["size"] + block - 1) // block)))
        with path.open("wb") as target:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, target, 1024 * 1024)
    else:
        for attempt in range(5):
            try:
                with urllib.request.urlopen(entry["url"], timeout=90) as r:
                    path.write_bytes(r.read())
                break
            except Exception:
                if attempt == 4:
                    raise
    if not valid(path):
        raise ValueError("Official HF hash mismatch: " + entry["path"])
    entry["local_sha256"] = sha(path)
    print("Verified model", entry["path"], flush=True)
    return entry


def main():
    cfg = json.loads((ROOT / "configs/paired_bsr/protocol.json").read_text())
    entries = []
    for kind, model in cfg["models"].items():
        data = get(
            "https://huggingface.co/api/models/"
            + model["repo"]
            + "/revision/"
            + model["revision"]
            + "?blobs=true"
        )
        for row in data["siblings"]:
            name = row["rfilename"]
            allowed = (
                (
                    name.endswith((".json", ".txt", ".model"))
                    or fnmatch.fnmatch(name, "**/*fp16.safetensors")
                )
                if kind == "generation"
                else (
                    name.endswith((".json", ".txt", ".safetensors"))
                    if kind == "grounding"
                    else name == model["checkpoint"]
                )
            )
            if not allowed:
                continue
            lfs = row.get("lfs") or {}
            entries.append(
                dict(
                    path=kind + "/" + name,
                    size=row["size"],
                    sha256=lfs.get("sha256"),
                    blob_id=row["blobId"],
                    url="https://huggingface.co/"
                    + model["repo"]
                    + "/resolve/"
                    + model["revision"]
                    + "/"
                    + name,
                )
            )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "DOWNLOAD_PLAN.json").write_text(json.dumps(entries, indent=2))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(fetch, entries))
    url = "https://codeload.github.com/facebookresearch/sam2/zip/" + cfg["sam2_code_commit"]
    with urllib.request.urlopen(url, timeout=120) as r:
        payload = r.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        for member in z.infolist():
            rel = Path(*Path(member.filename).parts[1:])
            if (
                not member.is_dir()
                and rel.parts
                and (rel.parts[0] == "sam2" or rel.name in ["LICENSE", "README.md", "setup.py"])
            ):
                target = (OUT / "sam2_source" / rel).resolve()
                if not target.is_relative_to((OUT / "sam2_source").resolve()):
                    raise ValueError("Unsafe path")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(member))
    files = [
        dict(path=p.relative_to(OUT).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
        for p in sorted(OUT.rglob("*"))
        if p.is_file() and p.name not in ["SHA256SUMS", "MANIFEST.json"]
    ]
    (OUT / "MANIFEST.json").write_text(
        json.dumps(dict(models=cfg["models"], official_hash_verified=rows, files=files), indent=2)
    )
    (OUT / "SHA256SUMS").write_text(
        "".join(r["sha256"] + "  " + r["path"] + "\n" for r in files), newline="\n"
    )
    print("MODELS_READY", sum(r["bytes"] for r in files), flush=True)


if __name__ == "__main__":
    main()
