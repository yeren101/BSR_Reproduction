# 中文阅读说明：结果导出包核验
# 输入/输出：检查归档成员、体积及哈希是否与清单一致。
# 核对重点：下载后先核验，再决定是否清理服务器原数据。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Validate the files in an extracted BSR archive against its MANIFEST.json."""
import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath, PureWindowsPath


def verify(folder):
    project = (folder / "BSR_reproduction").resolve(strict=True)
    rows = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))
    if not project.is_dir() or not isinstance(rows, list) or not rows:
        raise ValueError("Expected a project directory and a nonempty file manifest")
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid manifest row")
        name = row.get("path")
        if not isinstance(name, str) or not name:
            raise ValueError("Missing manifest path")
        relative = PurePosixPath(name)
        if (
            relative.is_absolute()
            or relative.as_posix() != name
            or not relative.parts
            or ".." in relative.parts
            or "\\" in name
            or PureWindowsPath(name).drive
        ):
            raise ValueError("Invalid manifest path: " + name)
        file = (project / relative).resolve(strict=True)
        if project not in file.parents or name in seen:
            raise ValueError("Out-of-project or repeated manifest path: " + name)
        seen.add(name)
        size, digest = row.get("bytes"), row.get("sha256")
        if (
            type(size) is not int
            or size < 0
            or not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
        ):
            raise ValueError("Invalid manifest entry: " + name)
        if not file.is_file() or file.stat().st_size != size:
            raise ValueError("Size or file type mismatch: " + name)
        check = hashlib.sha256()
        with file.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                check.update(chunk)
        if check.hexdigest() != digest:
            raise ValueError("SHA-256 mismatch: " + name)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Directory containing MANIFEST.json and BSR_reproduction/"
    )
    args = parser.parse_args()
    try:
        count = verify(args.folder)
    except (OSError, ValueError) as error:
        parser.exit(1, "Verification failed: %s\n" % error)
    print("Verified", count, "files")


if __name__ == "__main__":
    main()
