# 中文阅读说明：容器持久化数据完整导出
# 输入/输出：归档运行、生成数据、Notebook和代码，输出逐文件清单与压缩包哈希。
# 核对重点：包含100张配对数据；排除预训练权重与环境缓存，支持stdout流式下载。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Export generated data/results/code, excluding weights and env caches; one archive."""
import argparse, hashlib, io, json, os, sys, tarfile, time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stdout", action="store_true")
    a = p.parse_args()
    project = Path(os.environ.get("BSR_PROJECT", "/opt/bsr/project"))
    work = Path(os.environ.get("BSR_WORKSPACE", "/home/jovyan/work/bsr"))
    files = []
    # 明确列出可导出范围，包含原图、100/500/1000张生成数据、运行结果与Notebook。
    roots = [(work / n, n) for n in ["runs", "samples", "validation", "logs", "notebooks"]]
    roots += [
        (work / "assets" / n, "assets/" + n)
        for n in [
            "dev_data",
            "paired_bsr_100",
            "paired_bsr_500",
            "paired_bsr_1000",
            "notebook_smoke",
        ]
    ]
    roots += [(project / n, n) for n in ["scripts", "configs", "upstream"]]
    for root, name in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            # 权重与模型参数排除于结果包；它们可按固定来源重新下载。
            lower = path.name.lower()
            if (
                lower.endswith((".pt", ".pth", ".safetensors", ".ckpt"))
                or ".ckpt." in lower
                or lower.endswith(".pth.tar")
            ):
                continue
            files.append((path, name + "/" + path.relative_to(root).as_posix()))
    if not files:
        raise SystemExit("No results/data to export")
    folder = work / "exports"
    folder.mkdir(exist_ok=True)
    dest = folder / (
        "bsr_results_" + time.strftime("%Y%m%dT%H%M%S") + "_" + str(os.getpid()) + ".tar.gz"
    )
    temporary = dest.with_name(dest.name + ".partial")
    records = []
    with (
        tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz")
        if a.stdout
        else tarfile.open(temporary, "x:gz")
    ) as archive:
        for path, name in files:
            before = path.stat()
            digest = hashlib.sha256()

            class Reader:
                def __init__(self, source):
                    self.source = source

                def read(self, n):
                    block = self.source.read(n)
                    digest.update(block)
                    return block

            with path.open("rb") as f:
                info = archive.gettarinfo(str(path), arcname=name)
                # Follow only explicitly selected data/code files, not host symlinks in the archive.
                info.type = tarfile.REGTYPE
                info.linkname = ""
                info.size = before.st_size
                archive.addfile(info, Reader(f))
            # 导出过程中大小或修改时间变化即报错，避免得到运行中不断变化的快照。
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError("File changed during export: " + name)
            records.append(dict(path=name, bytes=before.st_size, sha256=digest.hexdigest()))
        payload = json.dumps(records, indent=2).encode()
        info = tarfile.TarInfo("MANIFEST.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    if not a.stdout:
        temporary.rename(dest)
        h = hashlib.sha256()
        with dest.open("rb") as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(block)
        dest.with_suffix(dest.suffix + ".sha256").write_text(
            h.hexdigest() + "  " + dest.name + "\n"
        )
        print("EXPORTED", dest)


if __name__ == "__main__":
    main()
