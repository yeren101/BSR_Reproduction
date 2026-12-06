# 中文阅读说明：配对环境隔离安装
# 输入/输出：审计旧资源并安装到新前缀，尽量复用现有离线包。
# 核对重点：不覆盖正在运行的旧项目或其Python环境。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Read old caches, install into a NEW prefix; never mutate the old project/env."""
import argparse, json, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old", default="/root/workspace/BSR_reproduction")
    p.add_argument("--new", default="/root/workspace/BSR_paired_1000")
    p.add_argument("--bundle", required=True)
    p.add_argument("--audit-only", action="store_true")
    a = p.parse_args()
    old = Path(a.old).resolve()
    new = Path(a.new).resolve()
    bundle = Path(a.bundle).resolve()
    workspace = old.parent
    if new == old or new.is_relative_to(old):
        raise SystemExit("New project must be outside the running project")
    meta = json.loads((bundle / "PIP_MANIFEST.json").read_text())
    missing = []
    found = {}
    import hashlib

    # 逐块计算SHA256，避免为校验而把整个大文件一次读入内存。
    def sha(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for b in iter(lambda: f.read(1024 * 1024), b""):
                h.update(b)
        return h.hexdigest()

    old_python = Path.home() / "miniforge3/envs/bsr-defenses/bin/python"
    query = 'import importlib.metadata as m,json; print(json.dumps({d.metadata["Name"].lower().replace("_","-"):d.version for d in m.distributions()}))'
    installed = json.loads(
        subprocess.check_output(
            [str(old_python), "-c", query],
            text=True,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1"),
        )
    )
    for row in meta["files"]:
        if a.audit_only and not row["reuse"]:
            # A tiny preflight bundle need not carry the new 1.25GB wheels.
            continue
        name, version = row["requirement"].split("==")
        if row["reuse"] and installed.get(name.lower().replace("_", "-")) == version:
            found[row["filename"]] = None
            continue
        candidates = [bundle / "new_packages" / row["filename"]]
        if row["reuse"]:
            candidates.append(workspace / row["reuse"])
        for candidate in candidates:
            if candidate.is_file() and sha(candidate) == row["sha256"]:
                found[row["filename"]] = candidate
                break
        else:
            missing.append(row["filename"])
    models = old / "assets/models"
    for prefix in [
        "inception_v3.ckpt",
        "inception_v4.ckpt",
        "inception_resnet_v2_2016_08_30.ckpt",
        "resnet_v2_101.ckpt",
    ]:
        if not (models / prefix).is_file() and not (models / (prefix + ".index")).is_file():
            missing.append("classifier:" + prefix)
    report = dict(
        old_project=str(old),
        new_project=str(new),
        reused_wheels=sum(bool(r["reuse"]) for r in meta["files"]),
        reused_wheel_bytes=sum(r["bytes"] for r in meta["files"] if r["reuse"]),
        new_files_verified=not a.audit_only,
        missing=missing,
    )
    print(json.dumps(report, indent=2), flush=True)
    (bundle / "SERVER_REUSE_AUDIT.json").write_text(json.dumps(report, indent=2))
    if missing:
        raise SystemExit(
            "Missing files listed above. Do not upload whole old packages; restore only these files."
        )
    if a.audit_only:
        return
    new.mkdir(parents=True, exist_ok=True)
    marker = new / ".incremental_install.json"
    if (new / "scripts").exists() and not marker.exists():
        raise SystemExit("Existing unrecognized new project; choose another --new")
    with zipfile.ZipFile(bundle / "project_code.zip") as z:
        z.extractall(new)
    marker.write_text(json.dumps(dict(bundle=str(bundle), old=str(old)), indent=2))
    (new / "assets").mkdir(exist_ok=True)
    link = new / "assets/models"
    if not link.exists():
        link.symlink_to(models, target_is_directory=True)
    elif link.resolve() != models:
        raise SystemExit("Unexpected classifier location")
    (new / "runs").mkdir(exist_ok=True)
    lock = new / "runs/.remaining.lock"
    if not lock.exists() and not lock.is_symlink():
        lock.symlink_to(old / "runs/.remaining.lock")
    wheels = new / "offline_packages"
    wheels.mkdir(exist_ok=True)
    for name, source in found.items():
        dest = wheels / name
        if source is not None and not dest.exists():
            dest.symlink_to(source)
    prefix = new / "envs/bsr-subjects"
    conda = Path.home() / "miniforge3/bin/conda"
    caches = [new / ".conda_cache", workspace / ".bsr_conda_pkgs", Path.home() / "miniforge3/pkgs"]
    env = dict(
        os.environ,
        CONDA_OFFLINE="true",
        CONDA_PKGS_DIRS=os.pathsep.join(map(str, caches)),
        PIP_NO_INDEX="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        CUDA_VISIBLE_DEVICES="-1",
    )
    env.pop("LD_LIBRARY_PATH", None)
    # Old standalone Conda archives can seed the new cache without uploading again.
    archives = workspace / "BSR_offline_conda_defenses/packages"
    if archives.exists():
        caches[0].mkdir(exist_ok=True)
        for source in archives.iterdir():
            if source.name.endswith((".conda", ".tar.bz2")):
                target = caches[0] / source.name
                if not target.exists():
                    shutil.copy2(source, target)
    # Full copies provide isolation even when a package installer overwrites files.
    if not (prefix / "conda-meta/history").exists():
        subprocess.run(
            [
                str(conda),
                "create",
                "-y",
                "--offline",
                "--copy",
                "-p",
                str(prefix),
                "--clone",
                str(old_python.parent.parent),
            ],
            env=env,
            check=True,
        )
    python = prefix / "bin/python"
    subprocess.run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--no-index",
            "--find-links",
            str(wheels),
            "-r",
            str(bundle / "requirements.txt"),
        ],
        env=env,
        check=True,
    )
    subprocess.run([str(python), "-m", "pip", "check"], env=env, check=True)
    subprocess.run(
        [
            str(python),
            "-c",
            'import torch,torchvision,transformers,diffusers,hydra,iopath;print("CPU_IMPORT_CHECK",torch.__version__,torchvision.__version__,transformers.__version__)',
        ],
        env=env,
        check=True,
    )
    # Model archive(s) are separate; this stage never requires or exercises GPU.
    print("PAIRED_CPU_ENV_READY", new, flush=True)
    print(
        "Keep the incremental bundle while installation uses its wheels; old environments were only read."
    )


if __name__ == "__main__":
    main()
