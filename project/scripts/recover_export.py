# 中文阅读说明：校验并恢复完整或分块归档
# 输入/输出：按清单合并读取分块，检查成员哈希并恢复数据。
# 核对重点：不能把缺块、半包或路径越界的成员当成可恢复结果。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Read a BSR export in place and print verified sha256sum lines to stdout."""

import argparse
import contextlib
import gzip
import hashlib
import json
import posixpath
import re
import sys
import tarfile
import zlib
from pathlib import Path, PurePosixPath


ARCHIVE = "BSR_full.tar.gz"
PROJECT = "BSR_reproduction/"
BLOCK = 1024 * 1024


def find_parts(folder):
    numbered = []
    for path in folder.glob(ARCHIVE + ".part*"):
        suffix = path.name[len(ARCHIVE + ".part") :]
        if not re.fullmatch(r"[0-9]+", suffix):
            raise ValueError("unexpected part name: " + path.name)
        numbered.append((int(suffix), path))
    paths = [p for _, p in sorted(numbered)]
    for index, path in enumerate(paths):
        expected = ARCHIVE + ".part%03d" % index
        if path.name != expected:
            raise ValueError("expected %s, found %s" % (expected, path.name))
    return paths


class FileSequence:
    """Read consecutive files through one stream and hash each file as it passes."""

    def __init__(self, paths):
        self.paths = iter(paths)
        self.file = None
        self.checksums = []

    def close(self):
        if self.file is not None:
            self.file.close()

    def read(self, size):
        data = bytearray()
        while len(data) < size:
            if self.file is None:
                path = next(self.paths, None)
                if path is None:
                    break
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError("missing or empty file: " + str(path))
                self.file = path.open("rb")
                self.digest = hashlib.sha256()
                self.name = path.name
            block = self.file.read(size - len(data))
            if block:
                self.digest.update(block)
                data.extend(block)
            else:
                self.checksums.append((self.digest.hexdigest(), self.name))
                self.file.close()
                self.file = None
        return bytes(data)


class ComparedStream:
    def __init__(self, primary, other):
        self.primary = primary
        self.other = other
        self.offset = 0
        self.digest = hashlib.sha256()

    def read(self, size):
        data = self.primary.read(size)
        if self.other is not None and self.other.read(size) != data:
            raise ValueError(
                "archive and joined parts differ near compressed offset %d; "
                "verify each with --source archive or --source parts" % self.offset
            )
        self.offset += len(data)
        self.digest.update(data)
        return data


def relative_path(name):
    if not name.startswith(PROJECT):
        raise ValueError("unexpected archive path: " + repr(name))
    name = name[len(PROJECT) :]
    if (
        not name
        or name.startswith("/")
        or "\\" in name
        or ".." in PurePosixPath(name).parts
        or PurePosixPath(name).as_posix() != name
        or name == "."
    ):
        raise ValueError("invalid project path: " + repr(name))
    return name


def verify_manifest(manifest, regular, links):
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("empty or invalid embedded manifest")
    expected = {}
    for row in manifest:
        if not isinstance(row, dict) or not isinstance(row.get("path"), str):
            raise ValueError("invalid manifest entry")
        path = relative_path(PROJECT + row["path"])
        if (
            path in expected
            or type(row.get("bytes")) is not int
            or row["bytes"] < 0
            or not re.fullmatch(r"[0-9a-f]{64}", str(row.get("sha256")))
        ):
            raise ValueError("invalid or repeated manifest entry: " + repr(path))
        expected[path] = (row["bytes"], row["sha256"])
    actual = set(regular) | set(links)
    if expected.keys() != actual:
        example = min(set(expected) ^ actual)
        raise ValueError("archive inventory differs from embedded manifest: " + repr(example))
    for path, identity in expected.items():
        target = path
        visited = set()
        while target in links:
            if target in visited:
                raise ValueError("cyclic link: " + repr(path))
            visited.add(target)
            target = links[target]
        if regular.get(target) != identity:
            raise ValueError("size/hash mismatch or unavailable link target: " + repr(path))
    return len(expected)


def verify_payload(compressed):
    regular = {}
    links = {}
    with gzip.GzipFile(fileobj=compressed, mode="rb") as raw:
        # Sequential member reads keep the gzip stream moving forward on split media.
        with tarfile.open(fileobj=raw, mode="r:") as tar:
            for item in tar:
                if item.name == "MANIFEST.json":
                    if not item.isreg():
                        raise ValueError("embedded manifest is not a regular file")
                    with tar.extractfile(item) as member:
                        manifest = json.load(member)
                    break
                path = relative_path(item.name)
                if path in regular or path in links:
                    raise ValueError("duplicate archive path: " + repr(path))
                if item.isreg():
                    digest = hashlib.sha256()
                    with tar.extractfile(item) as member:
                        for block in iter(lambda: member.read(BLOCK), b""):
                            digest.update(block)
                    regular[path] = (item.size, digest.hexdigest())
                elif item.islnk() or item.issym():
                    target = item.linkname
                    if item.issym():
                        target = posixpath.normpath(
                            posixpath.join(posixpath.dirname(item.name), target)
                        )
                    links[path] = relative_path(target)
                else:
                    raise ValueError("unexpected member type at " + repr(path))
            else:
                raise ValueError("embedded MANIFEST.json missing")

            # The exporter writes the manifest last. Check its block padding, both
            # tar terminators, and all remaining bytes, including the gzip trailer.
            required = (-item.size % tarfile.BLOCKSIZE) + 2 * tarfile.BLOCKSIZE
            if raw.read(required) != bytes(required):
                raise ValueError("truncated or invalid tar terminator after MANIFEST.json")
            for block in iter(lambda: raw.read(BLOCK), b""):
                if block.strip(b"\x00"):
                    raise ValueError("non-zero data after tar terminator")
    return verify_manifest(manifest, regular, links)


# 先校验归档结构与成员，再恢复结果，防止缺块或错误路径混入。
def recover(folder, source):
    if not folder.is_dir():
        raise ValueError("export directory does not exist: " + str(folder))
    archive = folder / ARCHIVE
    sets = []
    if source != "parts":
        if archive.exists():
            sets.append([archive])
        elif source == "archive":
            raise ValueError("archive missing: " + str(archive))
    if source != "archive":
        parts = find_parts(folder)
        if parts:
            sets.append(parts)
        elif source == "parts":
            raise ValueError("no parts in " + str(folder))
    if not sets:
        raise ValueError("no archive or parts in " + str(folder))
    print(
        "Verifying %s in %s ..." % (" and ".join(s[0].name for s in sets), folder),
        file=sys.stderr,
        flush=True,
    )
    with contextlib.ExitStack() as stack:
        streams = [stack.enter_context(contextlib.closing(FileSequence(paths))) for paths in sets]
        combined = ComparedStream(streams[0], streams[1] if len(streams) == 2 else None)
        count = verify_payload(combined)
        if combined.read(1):
            raise ValueError("unread compressed data after gzip end")
        print(
            "Verified %d manifest entries; compressed bytes=%d, SHA256=%s"
            % (count, combined.offset, combined.digest.hexdigest()),
            file=sys.stderr,
        )
        if len(sets) == 2:
            print("Joined parts are byte-for-byte identical to the archive.", file=sys.stderr)
        for stream in streams:
            for digest, name in stream.checksums:
                print(digest + "  " + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="timestamped directory containing archive or parts"
    )
    parser.add_argument(
        "--source",
        choices=("auto", "archive", "parts"),
        default="auto",
        help="auto validates every available representation and compares both if present",
    )
    args = parser.parse_args()
    try:
        recover(args.folder, args.source)
    except (ValueError, OSError, EOFError, tarfile.TarError, zlib.error) as error:
        sys.exit("Recovery check failed: %s" % error)
