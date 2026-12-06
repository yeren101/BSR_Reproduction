# 中文阅读说明：项目结果归档
# 输入/输出：流式打包实验数据、样本和结果，支持校验及分块输出。
# 核对重点：权重和环境缓存按规则排除，导出前应确认结果不再变化。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Stream a full project backup to one archive, numbered parts, or stdout."""
import argparse
import errno
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "BSR_full.tar.gz"
SKIP_DIRS = {"exports", ".git", "__pycache__", ".ipynb_checkpoints"}


class HashingReader:
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()

    def read(self, size):
        data = self.source.read(size)
        self.digest.update(data)
        return data


class ArchiveOutput:
    """Write and hash each transfer file as gzip produces bytes."""

    def __init__(self, directory, part_size):
        self.directory = directory
        self.part_size = part_size
        self.stream = None
        self.sums = []

    def open_part(self):
        self.name = ARCHIVE
        if self.part_size:
            self.name += ".part%03d" % len(self.sums)
        self.stream = (
            (self.directory / self.name).open("xb") if self.directory else sys.stdout.buffer
        )
        self.digest = hashlib.sha256()
        self.size = 0

    def close_part(self):
        if self.stream is None:
            return
        stream, self.stream = self.stream, None
        if self.directory:
            stream.close()
        else:
            stream.flush()
        self.sums.append(self.digest.hexdigest() + "  " + self.name)

    def write(self, data):
        view = memoryview(data)
        while view:
            if self.stream is None:
                self.open_part()
            chunk = view[: self.part_size - self.size] if self.part_size else view
            self.stream.write(chunk)
            self.digest.update(chunk)
            self.size += len(chunk)
            view = view[len(chunk) :]
            if self.part_size and self.size == self.part_size:
                self.close_part()
        return len(data)


def project_files(root):
    def walk_error(error):
        raise error

    for current, dirs, names in os.walk(root, onerror=walk_error):
        dirs[:] = sorted(name for name in dirs if name not in SKIP_DIRS)
        for name in sorted(names):
            path = Path(current) / name
            if not name.endswith((".part", ".partial")) and path.is_file():
                yield path


def write_archive(root, output):
    rows = []
    try:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=1, fileobj=output) as gzip_stream:
            with tarfile.open(
                mode="w|",
                fileobj=gzip_stream,
                bufsize=1024 * 1024,
                dereference=True,
                copybufsize=1024 * 1024,
            ) as archive:
                for path in project_files(root):
                    relative = path.relative_to(root).as_posix()
                    with path.open("rb") as source:
                        before = os.fstat(source.fileno())
                        info = archive.gettarinfo(
                            fileobj=source, arcname="BSR_reproduction/" + relative
                        )
                        reader = HashingReader(source)
                        archive.addfile(info, reader)
                        after = os.fstat(source.fileno())
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        raise ValueError("File changed during export: " + relative)
                    rows.append(
                        {"path": relative, "bytes": info.size, "sha256": reader.digest.hexdigest()}
                    )

                manifest = (json.dumps(rows, indent=2) + "\n").encode("utf-8")
                info = tarfile.TarInfo("MANIFEST.json")
                info.size = len(manifest)
                archive.addfile(info, io.BytesIO(manifest))
    finally:
        output.close_part()
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chunk-mib",
        type=int,
        metavar="MIB",
        help="Write only numbered parts of this size instead of one archive",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Parent directory for timestamped exports (default: project/exports)",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Stream one archive to standard output, with its SHA-256 on standard error",
    )
    args = parser.parse_args()
    if args.chunk_mib is not None and args.chunk_mib < 1:
        parser.error("--chunk-mib must be positive")
    if args.stdout and (args.output_dir or args.chunk_mib):
        parser.error(
            "--stdout writes a single archive and cannot be combined with file output options"
        )
    if args.stdout:
        if sys.stdout.isatty():
            parser.error("Redirect stdout to a binary file or pipe")
        output = ArchiveOutput(None, None)
        write_archive(ROOT, output)
        print(output.sums[0], file=sys.stderr)
        return

    base = (args.output_dir or ROOT / "exports").resolve()
    if base == ROOT or (ROOT in base.parents and (ROOT / "exports") not in (base, *base.parents)):
        parser.error("Use project/exports or a destination outside the project")
    base.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    with tempfile.TemporaryDirectory(prefix=stamp + "_", suffix=".partial", dir=str(base)) as tmp:
        stage = Path(tmp)
        dest = stage.with_suffix("")
        output = ArchiveOutput(stage, args.chunk_mib * 1024**2 if args.chunk_mib else None)
        manifest = write_archive(ROOT, output)
        (stage / "MANIFEST.json").write_bytes(manifest)
        (stage / "SHA256SUMS").write_bytes(("\n".join(output.sums) + "\n").encode("ascii"))
        stage.rename(dest)
    print(dest, flush=True)


if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        if error.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", 122)):
            sys.exit(
                "Export incomplete: destination is out of space or over quota. "
                "Use --output-dir on another volume, or redirect --stdout to a remote receiver."
            )
        raise
