# 中文阅读说明：配对实验增量打包
# 输入/输出：区分旧缓存可复用内容和新增代码、环境包及模型。
# 核对重点：减少重复上传，安装目标与原运行目录保持隔离。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Publish only new wheels and new models; keep prior large assets off the upload list."""
import argparse, json, os, shutil, zipfile
from pathlib import Path
from paired_geometry import ROOT, sha

DEPLOY = ROOT.parent / "BSR_deployment"
BUILD = DEPLOY / "BSR_paired_incremental"
UPLOAD = DEPLOY / "BSR_paired_upload"


def archive_files(dest, files, stored=False):
    with zipfile.ZipFile(
        dest,
        "w",
        zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED,
        compresslevel=None if stored else 6,
        allowZip64=True,
    ) as z:
        for p, name in files:
            z.write(p, name)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
    dest.with_suffix(".zip.sha256").write_text(sha(dest) + "  " + dest.name + "\n", newline="\n")
    print("READY", dest.name, dest.stat().st_size, flush=True)


def environment():
    BUILD.mkdir(exist_ok=True)
    UPLOAD.mkdir(exist_ok=True)
    meta = json.loads((DEPLOY / "BSR_offline_paired/MANIFEST.json").read_text())
    meta["files"] = [
        r for r in meta["files"] if r["requirement"].split("==")[0] not in ["setuptools", "wheel"]
    ]
    (BUILD / "PIP_MANIFEST.json").write_text(json.dumps(meta, indent=2))
    (BUILD / "requirements.txt").write_text(
        "".join(r["requirement"] + "\n" for r in meta["files"]), newline="\n"
    )
    (BUILD / "new_packages").mkdir(exist_ok=True)
    for r in meta["files"]:
        if r["reuse"]:
            continue
        dest = BUILD / "new_packages" / r["filename"]
        if not dest.exists():
            os.link(DEPLOY / "BSR_offline_paired/packages" / r["filename"], dest)
    scripts = [
        "paired_geometry.py",
        "paired_subject_assets.py",
        "prepare_paired_models.py",
        "run_paired_bsr.py",
        "remaining_failures.py",
        "attack_table12.py",
        "evaluate.py",
        "evaluate_all.py",
        "samples.py",
        "resume_core_suite.py",
        "bootstrap_conda.sh",
    ]
    files = [(ROOT / "scripts" / n, "scripts/" + n) for n in scripts]
    files.extend(
        (p, p.relative_to(ROOT).as_posix()) for p in (ROOT / "upstream/nets").rglob("*.py")
    )
    files.append((ROOT / "upstream/mi_bsr.py", "upstream/mi_bsr.py"))
    files.extend(
        (p, p.relative_to(ROOT).as_posix()) for p in (ROOT / "configs/paired_bsr").glob("*.json")
    )
    files.append((ROOT / "assets/paired_bsr_1000/plan.json", "assets/paired_bsr_1000/plan.json"))
    algorithm = BUILD / "ALGORITHM.txt"
    algorithm.write_text(
        (ROOT / "PAIRED_BSR_README.txt").read_text(encoding="utf-8").split("三、部署")[0],
        encoding="utf-8",
        newline="\n",
    )
    files.append((algorithm, "ALGORITHM.txt"))
    prepare = BUILD / "run_prepare_paired.sh"
    prepare.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
exec 9>runs/.remaining.lock
flock -n 9 || { echo 'Other GPU suite is running; wait before preparing images.'; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CONDA_PREFIX="$PWD/envs/bsr-subjects"
export PATH="$CONDA_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib"
for stage in plan generate extract compose recenter review; do
    "$CONDA_PREFIX/bin/python" scripts/paired_subject_assets.py "$stage"
done
echo 'CANDIDATES_READY_FOR_REVIEW'
""",
        newline="\n",
    )
    files.append((prepare, "scripts/run_prepare_paired.sh"))
    archive_files(BUILD / "project_code.zip", files)
    shutil.copy2(ROOT / "scripts/install_paired_incremental.py", BUILD / "install.py")
    install = BUILD / "install.sh"
    install.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
log="install_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$log") 2>&1
"$HOME/miniforge3/bin/python" install.py --bundle "$PWD" "$@"
""",
        newline="\n",
    )
    files = [
        (p, "BSR_paired_incremental/" + p.relative_to(BUILD).as_posix())
        for p in BUILD.rglob("*")
        if p.is_file() and p.name not in ["run_prepare_paired.sh", "ALGORITHM.txt"]
    ]
    archive_files(UPLOAD / "paired_environment.zip", files, stored=True)
    archive_files(
        UPLOAD / "paired_reuse_check.zip",
        [
            (BUILD / n, "BSR_paired_incremental/" + n)
            for n in ["install.py", "install.sh", "PIP_MANIFEST.json"]
        ],
    )
    report = dict(
        runtime_packages=len(meta["files"]),
        reused_packages=sum(bool(r["reuse"]) for r in meta["files"]),
        reused_wheel_bytes=sum(r["bytes"] for r in meta["files"] if r["reuse"]),
        new_packages=sum(not r["reuse"] for r in meta["files"]),
        new_wheel_bytes=sum(r["bytes"] for r in meta["files"] if not r["reuse"]),
        existing_tf_env="bsr-tf25 reused unchanged",
        existing_defense_env="bsr-defenses cloned with --copy; source unchanged",
        existing_classifier_weights="referenced by symlink; no upload",
        linux_install="pending on server",
        gpu_tests="not performed",
    )
    (UPLOAD / "REUSE_REPORT.json").write_text(json.dumps(report, indent=2))


def models():
    base = ROOT / "models/paired_subjects"
    manifest = json.loads((base / "MANIFEST.json").read_text())
    for row in manifest["files"]:
        if sha(base / row["path"]) != row["sha256"]:
            raise ValueError("Changed model file")
    for kind, name in [
        ("generation", "paired_generator.zip"),
        ("grounding", "paired_detector.zip"),
        ("sam2", "paired_segmenter.zip"),
    ]:
        paths = list((base / kind).rglob("*"))
        if kind == "sam2":
            paths += list((base / "sam2_source").rglob("*")) + [
                base / "MANIFEST.json",
                base / "SHA256SUMS",
            ]
        files = [
            (p, "models/paired_subjects/" + p.relative_to(base).as_posix())
            for p in paths
            if p.is_file()
        ]
        archive_files(UPLOAD / name, files)
    files = sorted(p for p in UPLOAD.iterdir() if p.suffix == ".zip")
    (UPLOAD / "SHA256SUMS").write_text(
        "".join(sha(p) + "  " + p.name + "\n" for p in files), newline="\n"
    )
    print("ALL_PAIRED_UPLOAD_FILES_READY", sum(p.stat().st_size for p in files), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models-only", action="store_true")
    a = p.parse_args()
    if a.models_only:
        models()
    else:
        environment()
