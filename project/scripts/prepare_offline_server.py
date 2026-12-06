# 中文阅读说明：服务器离线材料准备
# 输入/输出：下载并整理目标Linux的Conda包和防御依赖。
# 核对重点：仅准备部署材料，不代表创建了可运行GPU环境。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Build Linux offline Conda and defense pip bundles on the local Windows host.

Run micromamba cross-platform dry-run solves first; inputs and provenance are
kept in BSR_deployment/BSR_offline_conda_{tf25,defenses}/solve.json.
Every archive is checked against the upstream SHA256 before packaging.
"""
import concurrent.futures
import importlib.util
import json
from pathlib import Path
import shutil
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT.parent / "BSR_deployment"
spec = importlib.util.spec_from_file_location(
    "tf_download", ROOT / "scripts/prepare_offline_tf25.py"
)
download = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download)


def package(out):
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and not p.name.endswith((".partial", ".log")):
                z.write(p, out.name + "/" + p.relative_to(out).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    archive.with_suffix(".zip.sha256").write_text(
        download.sha(archive) + "  " + archive.name + "\n", encoding="utf-8", newline="\n"
    )
    print("READY", archive.name, archive.stat().st_size, flush=True)


def fetch_conda(row, out):
    assert row["subdir"] in ("linux-64", "noarch")
    dest = out / "packages" / row["fn"]
    if dest.exists() and download.sha(dest) == row["sha256"]:
        return
    entry = dict(filename=row["fn"], size=row["size"], url=row["url"])
    part = dest.with_name(dest.name + ".partial")
    for attempt in range(4):
        try:
            if row["size"] > 64 * 1024 * 1024:
                download.download_large(entry, part)
            else:
                with urllib.request.urlopen(row["url"], timeout=90) as response, part.open(
                    "wb"
                ) as target:
                    shutil.copyfileobj(response, target)
            assert part.stat().st_size == row["size"]
            assert download.sha(part) == row["sha256"], "SHA256 mismatch: " + row["fn"]
            part.replace(dest)
            print("Verified", row["fn"], flush=True)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(attempt + 1)


def conda_bundle(kind):
    out = DEPLOY / ("BSR_offline_conda_" + kind)
    rows = json.loads((out / "solve.json").read_text())["actions"]["LINK"]
    (out / "packages").mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda r: fetch_conda(r, out), rows))
    name = "bsr-tf25" if kind == "tf25" else "bsr-defenses"
    (out / "MANIFEST.json").write_text(
        json.dumps(
            dict(
                environment=name,
                platform="linux-64",
                glibc_minimum="2.35 deployment target",
                files=rows,
                gpu_test="not performed",
            ),
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    (out / "SHA256SUMS").write_text(
        "".join(r["sha256"] + "  packages/" + r["fn"] + "\n" for r in rows),
        encoding="utf-8",
        newline="\n",
    )
    (out / "install.sh").write_text(
        """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ "$(uname -sm)" == 'Linux x86_64' ]] || { echo 'Linux x86_64 required'; exit 1; }
CONDA_EXE="${BSR_CONDA:-$HOME/miniforge3/bin/conda}"
[[ -x "$CONDA_EXE" ]] || { echo 'Install Miniforge first'; exit 1; }
tr -d '\\r' < SHA256SUMS | sha256sum -c -
SPEC="$(mktemp)"
trap 'rm -f "$SPEC"' EXIT
printf '@EXPLICIT\\n' > "$SPEC"
while read -r digest relative; do
  printf 'file://%s/%s\\n' "$PWD" "$relative" >> "$SPEC"
done < SHA256SUMS
if "$CONDA_EXE" list -n ENV_NAME --json >/dev/null 2>&1; then
  "$CONDA_EXE" install -y -n ENV_NAME --offline --file "$SPEC"
else
  "$CONDA_EXE" create -y -n ENV_NAME --offline --file "$SPEC"
fi
"$CONDA_EXE" run -n ENV_NAME python -c 'import sys;print(sys.version)'
""".replace(
            "ENV_NAME", name
        ),
        encoding="utf-8",
        newline="\n",
    )
    package(out)


def defense_pip():
    out = DEPLOY / "BSR_offline_defenses"
    out.mkdir(exist_ok=True)
    (out / "packages").mkdir(exist_ok=True)
    download.OUT = out
    platforms = ["manylinux_2_%d_x86_64" % n for n in range(35, 4, -1)]
    platforms += [
        "manylinux2014_x86_64",
        "manylinux2010_x86_64",
        "manylinux1_x86_64",
        "linux_x86_64",
    ]
    tags = list(download.cpython_tags((3, 10), ["cp310"], platforms))
    tags += list(download.compatible_tags((3, 10), "cp310", platforms))
    download.RANK = {t: i for i, t in reversed(list(enumerate(tags)))}
    requirements = (DEPLOY / "requirements-defenses-linux-py310.txt").read_text()
    specs = [s.strip() for s in requirements.splitlines() if s.strip() and not s.startswith("#")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = sorted(pool.map(download.fetch, specs), key=lambda x: x["requirement"])
    # The shared checker is parameterized below for the Linux CPython 3.10 target.
    checker = (ROOT / "scripts/prepare_offline_tf25.py").read_text()
    checker = checker[
        checker.index("def verify_dependencies(rows):") : checker.index("\ndef main():")
    ]
    checker = checker.replace("3.8.18", "3.10.22").replace("3.8", "3.10")
    namespace = dict(download.__dict__)
    exec(checker, namespace)
    namespace["verify_dependencies"](rows)
    (out / "requirements-linux-py310.txt").write_text(requirements, encoding="utf-8", newline="\n")
    (out / "MANIFEST.json").write_text(
        json.dumps(
            dict(
                target="Linux x86_64 CPython 3.10, glibc 2.35",
                files=rows,
                dependency_closure="verified for Linux Python 3.10",
                gpu_test="not performed",
            ),
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    (out / "SHA256SUMS").write_text(
        "".join(r["sha256"] + "  packages/" + r["filename"] + "\n" for r in rows),
        encoding="utf-8",
        newline="\n",
    )
    (out / "install.sh").write_text(
        """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -c 'import sys,platform; assert sys.version_info[:2]==(3,10); assert sys.platform=="linux" and platform.machine()=="x86_64"'
tr -d '\\r' < SHA256SUMS | sha256sum -c -
python -m pip install --no-index --find-links ./packages -r requirements-linux-py310.txt
python -m pip check
""",
        encoding="utf-8",
        newline="\n",
    )
    package(out)


if __name__ == "__main__":
    conda_bundle("tf25")
    conda_bundle("defenses")
    defense_pip()
