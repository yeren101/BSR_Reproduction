# 中文阅读说明：配对实验模型下载入口
# 输入/输出：下载固定revision的SDXL、GroundingDINO和SAM2权重及SAM源码。
# 核对重点：HF_ENDPOINT可覆盖镜像地址；校验完整权重后才能生成图像。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Download pinned models via HF-Mirror (override with HF_ENDPOINT/--endpoint).

Keep .cache/huggingface in each local_dir: huggingface_hub resumes interrupted
downloads automatically. SAM2 source still comes from the pinned GitHub commit.
"""
import argparse, json, os, sys, time, urllib.request, urllib.parse, zipfile, io
from pathlib import Path
from paired_geometry import ROOT, sha


# Official LFS digests recorded from the fixed revisions, not mirror progress bars.
KNOWN_WEIGHTS = {
    "generation": {
        "repo": "stabilityai/sdxl-turbo",
        "revision": "71153311d3dbb46851df1931d3ca6e939de83304",
        "files": [
            {
                "path": "text_encoder/model.fp16.safetensors",
                "bytes": 246144152,
                "sha256": "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd",
            },
            {
                "path": "text_encoder_2/model.fp16.safetensors",
                "bytes": 1389382176,
                "sha256": "ec310df2af79c318e24d20511b601a591ca8cd4f1fce1d8dff822a356bcdb1f4",
            },
            {
                "path": "unet/diffusion_pytorch_model.fp16.safetensors",
                "bytes": 5135149760,
                "sha256": "48fa46161a745f48d4054df3fe13804ee255486bca893403b60373c188fd1bdb",
            },
            {
                "path": "vae/diffusion_pytorch_model.fp16.safetensors",
                "bytes": 167335342,
                "sha256": "02ee4bd18e5d16e7fe5fc5b85b4aefa2cba6db28897f674226c9d6ddd2f34f06",
            },
        ],
    },
    "grounding": {
        "repo": "IDEA-Research/grounding-dino-tiny",
        "revision": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
        "files": [
            {
                "path": "model.safetensors",
                "bytes": 689359096,
                "sha256": "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3",
            }
        ],
    },
    "sam2": {
        "repo": "facebook/sam2.1-hiera-tiny",
        "revision": "de431c4043854a71d8101e17995dfe596bf101a5",
        "files": [
            {
                "path": "sam2.1_hiera_tiny.pt",
                "bytes": 156008466,
                "sha256": "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69",
            }
        ],
    },
}


# 核对模型文件完整性；存在同名文件不代表下载完整。
def verify_weights(name, item, folder):
    expected = KNOWN_WEIGHTS.get(name)
    if not expected or (item["repo"], item["revision"]) != (expected["repo"], expected["revision"]):
        raise ValueError("No pinned hash reference for modified model recipe: " + name)
    for row in expected["files"]:
        path = folder / row["path"]
        if not path.is_file() or path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
            raise ValueError(
                "Incomplete/corrupt weight: "
                + str(path)
                + ". Existing files retained; do not delete the whole model/cache folder."
            )
        print("WEIGHT_HASH_OK", name + "/" + row["path"], flush=True)


# 复用断点缓存并按有限次数重试，网络失败不会变成成功状态。
def download_with_retry(download, repo, retries, **kwargs):
    for attempt in range(retries):
        try:
            return download(repo, **kwargs)
        except OSError:
            if attempt + 1 == retries:
                raise
            print(
                "Download interrupted; retry %d/%d, retaining cache." % (attempt + 2, retries),
                flush=True,
            )
            time.sleep(min(2**attempt, 8))


# 下载源可由HF_ENDPOINT或命令行覆盖；模型revision保持固定，禁止把半文件当作已完成权重。
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default=str(ROOT / "models/paired_subjects"))
    p.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--retries", type=int, default=3)
    a = p.parse_args()
    if not 1 <= a.workers <= 16 or not 1 <= a.retries <= 10:
        p.error("workers must be 1..16; retries must be 1..10")
    endpoint = a.endpoint.rstrip("/")
    url = urllib.parse.urlparse(endpoint)
    if url.scheme not in ["https", "http"] or not url.netloc or url.username or url.password:
        p.error("--endpoint / HF_ENDPOINT must be an HTTP(S) URL without embedded credentials")
    # Set environment before importing the Hub: its constants are read at import.
    os.environ["HF_ENDPOINT"] = endpoint
    # Disable the failing Xet path before importing huggingface_hub (also on newer Hub).
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    from huggingface_hub import snapshot_download

    print(
        "Hugging Face endpoint:", endpoint, "; backend=HTTP; workers=" + str(a.workers), flush=True
    )
    cfg = json.loads((ROOT / "configs/paired_bsr/protocol.json").read_text())
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    for name, item in cfg["models"].items():
        patterns = (
            ["*.json", "*.txt", "*.model", "**/*fp16.safetensors"]
            if name == "generation"
            else [item["checkpoint"]] if name == "sam2" else ["*.json", "*.txt", "*.safetensors"]
        )
        # Explicit endpoint also works if another module imported the Hub earlier.
        # force_download=False keeps completed files and the Hub's automatic resume.
        download_with_retry(
            snapshot_download,
            item["repo"],
            a.retries,
            revision=item["revision"],
            local_dir=out / name,
            allow_patterns=patterns,
            endpoint=endpoint,
            force_download=False,
            etag_timeout=int(os.environ["HF_HUB_ETAG_TIMEOUT"]),
            max_workers=a.workers,
        )
        verify_weights(name, item, out / name)
    commit = cfg["sam2_code_commit"]
    url = "https://codeload.github.com/facebookresearch/sam2/zip/" + commit
    source = out / "sam2_source"
    if not (source / "sam2/build_sam.py").exists():
        payload = urllib.request.urlopen(url, timeout=120).read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for member in archive.infolist():
                rel = Path(*Path(member.filename).parts[1:])
                if (
                    not member.is_dir()
                    and rel.parts
                    and (rel.parts[0] == "sam2" or rel.name in ["LICENSE", "README.md", "setup.py"])
                ):
                    target = (source / rel).resolve()
                    try:
                        target.relative_to(source.resolve())
                    except ValueError:
                        raise ValueError("Unsafe source archive path")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(member))
    files = [
        dict(path=f.relative_to(out).as_posix(), bytes=f.stat().st_size, sha256=sha(f))
        for f in sorted(out.rglob("*"))
        if f.is_file() and ".cache" not in f.parts and f.name not in ["MANIFEST.json", "SHA256SUMS"]
    ]
    (out / "MANIFEST.json").write_text(
        json.dumps(
            dict(
                models=cfg["models"],
                download_endpoint=endpoint,
                sam2_code_commit=commit,
                files=files,
            ),
            indent=2,
        )
    )
    with (out / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("".join(r["sha256"] + "  " + r["path"] + "\n" for r in files))
    print("Models ready:", out)


if __name__ == "__main__":
    main()
