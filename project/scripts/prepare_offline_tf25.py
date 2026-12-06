# 中文阅读说明：TF2.5离线环境包准备
# 输入/输出：固定Python、CUDA、cuDNN与pip依赖并核验下载完整性。
# 核对重点：旧TF环境版本严格约束，不直接安装最新依赖覆盖。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Download verified Linux x86_64 / CPython 3.8 distributions on any host.

Uses the transitive versions from the recorded successful CPU validation.
This is a pip bundle, not a portable Conda/CUDA environment.
"""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request
import zipfile

try:
    from packaging.tags import cpython_tags, compatible_tags
    from packaging.utils import parse_wheel_filename, canonicalize_name
    from packaging.requirements import Requirement
    from packaging.version import Version
except ImportError:
    from pip._vendor.packaging.tags import cpython_tags, compatible_tags
    from pip._vendor.packaging.utils import parse_wheel_filename, canonicalize_name
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "BSR_deployment" / "BSR_offline_tf25"
PLATFORMS = [
    "manylinux_2_17_x86_64",
    "manylinux2014_x86_64",
    "manylinux_2_12_x86_64",
    "manylinux2010_x86_64",
    "manylinux_2_5_x86_64",
    "manylinux1_x86_64",
]
TAGS = list(cpython_tags((3, 8), ["cp38"], PLATFORMS))
TAGS += list(compatible_tags((3, 8), "cp38", PLATFORMS))
RANK = {tag: i for i, tag in enumerate(TAGS)}


# 逐块计算SHA256，避免为校验而把整个大文件一次读入内存。
def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download_large(entry, part):
    """Persist range chunks outside the deliverable, with a final PyPI hash check."""
    cache = OUT.parent / "BSR_offline_download_cache" / entry["filename"]
    cache.mkdir(parents=True, exist_ok=True)
    size, block = entry["size"], 8 * 1024 * 1024
    count = (size + block - 1) // block
    # Preserve completed ranges from an interrupted sequential download.
    if part.exists():
        with part.open("rb") as source:
            for i in range(min(part.stat().st_size // block, count)):
                data = source.read(block)
                chunk = cache / ("%05d.chunk" % i)
                if not chunk.exists():
                    chunk.write_bytes(data)

    def one(i):
        start, end = i * block, min((i + 1) * block, size) - 1
        chunk = cache / ("%05d.chunk" % i)
        if chunk.exists() and chunk.stat().st_size == end - start + 1:
            return chunk
        for attempt in range(4):
            try:
                request = urllib.request.Request(
                    entry["url"], headers={"Range": "bytes=%d-%d" % (start, end)}
                )
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206 or response.headers.get(
                        "Content-Range"
                    ) != "bytes %d-%d/%d" % (start, end, size):
                        raise RuntimeError("Server did not honor requested byte range")
                    data = response.read()
                if len(data) != end - start + 1:
                    raise RuntimeError("Incomplete range")
                chunk.write_bytes(data)
                print("Downloaded %s range %d/%d" % (entry["filename"], i + 1, count), flush=True)
                return chunk
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        chunks = list(pool.map(one, range(count)))
    with part.open("wb") as target:
        for chunk in chunks:
            with chunk.open("rb") as source:
                shutil.copyfileobj(source, target, 1024 * 1024)


def fetch(spec):
    name, version = spec.split("==")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(
                "https://pypi.org/pypi/%s/%s/json" % (name, version), timeout=60
            ) as response:
                meta = json.load(response)
            candidates = []
            for entry in meta["urls"]:
                if entry.get("yanked"):
                    continue
                if entry["filename"].endswith(".whl"):
                    tags = parse_wheel_filename(entry["filename"])[3]
                    matches = [RANK[t] for t in tags if t in RANK]
                    if matches:
                        candidates.append((min(matches), entry))
            if candidates:
                entry = min(candidates, key=lambda x: (x[0], x[1]["filename"]))[1]
            elif canonicalize_name(name) in {"wrapt", "termcolor"}:
                entry = next(
                    e for e in meta["urls"] if e["packagetype"] == "sdist" and not e.get("yanked")
                )
            else:
                raise RuntimeError("No compatible Linux cp38 wheel for " + spec)
            dest = OUT / "packages" / entry["filename"]
            expected = entry["digests"]["sha256"]
            if not dest.exists() or sha(dest) != expected:
                part = dest.with_name(dest.name + ".partial")
                if entry["size"] > 64 * 1024 * 1024:
                    download_large(entry, part)
                else:
                    with urllib.request.urlopen(entry["url"], timeout=60) as response, part.open(
                        "wb"
                    ) as stream:
                        shutil.copyfileobj(response, stream, 1024 * 1024)
                if sha(part) != expected:
                    raise RuntimeError("SHA256 mismatch: " + entry["filename"])
                part.replace(dest)
            print("Verified " + entry["filename"], flush=True)
            return {
                "requirement": spec,
                "filename": entry["filename"],
                "bytes": dest.stat().st_size,
                "sha256": expected,
                "url": entry["url"],
                "kind": entry["packagetype"],
            }
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def verify_dependencies(rows):
    import email

    versions = {
        canonicalize_name(r["requirement"].split("==")[0]): Version(r["requirement"].split("==")[1])
        for r in rows
    }
    target = dict(
        implementation_name="cpython",
        implementation_version="3.8.18",
        os_name="posix",
        platform_machine="x86_64",
        platform_release="",
        platform_system="Linux",
        platform_version="",
        python_full_version="3.8.18",
        platform_python_implementation="CPython",
        python_version="3.8",
        sys_platform="linux",
        extra="",
    )
    errors = []
    for row in rows:
        if row["kind"] != "bdist_wheel":
            continue
        with zipfile.ZipFile(OUT / "packages" / row["filename"]) as archive:
            metadata = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
            msg = email.message_from_bytes(archive.read(metadata))
        python_spec = msg.get("Requires-Python")
        if python_spec:
            from_spec = Requirement("python" + python_spec)
            if Version("3.8.18") not in from_spec.specifier:
                errors.append(row["requirement"] + " requires Python " + python_spec)
        for raw in msg.get_all("Requires-Dist", []):
            req = Requirement(raw)
            if req.marker and not req.marker.evaluate(target):
                continue
            version = versions.get(canonicalize_name(req.name))
            if version is None or version not in req.specifier:
                errors.append(row["requirement"] + " requires " + raw + "; bundled=" + str(version))
    if errors:
        raise RuntimeError("Linux dependency closure failed:\n" + "\n".join(errors))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "packages").mkdir(exist_ok=True)
    specs = [
        s.strip()
        for s in (ROOT / "validation/windows_cpu_requirements.txt").read_text().splitlines()
        if s.strip() and not s.startswith("#")
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        rows = sorted(pool.map(fetch, specs), key=lambda r: r["requirement"].lower())
    verify_dependencies(rows)
    (OUT / "requirements-linux-py38.txt").write_text(
        "\n".join(specs) + "\n", encoding="utf-8", newline="\n"
    )
    (OUT / "requirements-project.txt").write_text(
        (ROOT / "requirements-tf25.txt").read_text(), encoding="utf-8", newline="\n"
    )
    (OUT / "MANIFEST.json").write_text(
        json.dumps(
            {
                "target": "Linux x86_64, CPython 3.8.18, glibc >= 2.17",
                "scope": "Core TensorFlow pip dependencies; excludes Conda, CUDA, cuDNN and PyTorch defenses",
                "transitive_version_source": "validation/windows_cpu_requirements.txt; wheel dependency closure checked for Linux",
                "server_install_and_gpu_test": "not performed",
                "files": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    (OUT / "SHA256SUMS").write_text(
        "".join(r["sha256"] + "  packages/" + r["filename"] + "\n" for r in rows),
        encoding="utf-8",
        newline="\n",
    )
    (OUT / "install.sh").write_text(
        """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -c 'import sys,platform; assert sys.version_info[:2]==(3,8), "Activate bsr-tf25 / Python 3.8 first"; assert sys.platform=="linux" and platform.machine()=="x86_64", "Linux x86_64 required"'
tr -d '\\r' < SHA256SUMS | sha256sum -c -
# Build tools are bundled; the two upstream sdist-only releases build locally.
python -m pip install --no-index --find-links ./packages 'setuptools==75.3.4' 'wheel==0.45.1'
python -m pip install --no-index --find-links ./packages --no-build-isolation -r requirements-linux-py38.txt
python -m pip check
echo 'Offline pip installation complete. Run the project setup and GPU checks next.'
""",
        encoding="utf-8",
        newline="\n",
    )
    (OUT / "README.txt").write_text(
        """Core BSR offline pip packages, Linux x86_64 / CPython 3.8.
Activate the existing bsr-tf25 Conda environment, then: bash install.sh
Do not copy a Windows site-packages or Conda environment to Linux.
This bundle does not include Conda, CUDA, cuDNN, drivers, or the PyTorch defense environment.
wrapt 1.12.1 and termcolor 1.1.0 are official source distributions; built on server using bundled setuptools/wheel.
wrapt's upstream setup supports a Python fallback when no compiler is available.
SHA256 checked against the official PyPI JSON API for every distribution.
All wheel dependency metadata checked for Linux/Python 3.8; server installation/GPU execution not yet tested.
""",
        encoding="utf-8",
        newline="\n",
    )
    archive_path = OUT.parent / "BSR_offline_tf25.zip"
    with zipfile.ZipFile(
        archive_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True
    ) as archive:
        for path in sorted(OUT.rglob("*")):
            if path.is_file() and not path.name.endswith(".partial"):
                archive.write(path, "BSR_offline_tf25/" + path.relative_to(OUT).as_posix())
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
    archive_path.with_suffix(".zip.sha256").write_text(
        sha(archive_path) + "  " + archive_path.name + "\n", encoding="utf-8", newline="\n"
    )
    print(
        "READY %s: %s bytes, %s packages" % (archive_path, archive_path.stat().st_size, len(rows)),
        flush=True,
    )


if __name__ == "__main__":
    main()
