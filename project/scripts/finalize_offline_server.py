# 中文阅读说明：离线部署清单定稿
# 输入/输出：汇总已下载环境包、资源与校验信息。
# 核对重点：清单只说明交付范围，不代表服务器已完成GPU实验。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Assemble the verified upload folder without duplicating large local files."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT.parent / "BSR_deployment"
spec = importlib.util.spec_from_file_location(
    "offline_server", ROOT / "scripts/prepare_offline_server.py"
)
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def main():
    # Regenerate these two archives after the final install-script review.
    for name in ["BSR_offline_conda_tf25", "BSR_offline_conda_defenses"]:
        build.package(DEPLOY / name)
    names = [
        "BSR_code.zip",
        "BSR_assets.zip",
        "BSR_defense_assets.zip",
        "BSR_research_v3.zip",
        "BSR_offline_tf25.zip",
        "BSR_offline_conda_tf25.zip",
        "BSR_offline_conda_defenses.zip",
        "BSR_offline_defenses.zip",
    ]
    out = DEPLOY / "BSR_server_upload"
    out.mkdir(exist_ok=True)
    records = []
    for name in names:
        source = DEPLOY / name
        with zipfile.ZipFile(source) as z:
            assert z.testzip() is None, name
            count = len(z.infolist())
        target = out / name
        if not target.exists():
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
        assert build.download.sha(source) == build.download.sha(target)
        records.append(
            dict(
                name=name,
                bytes=target.stat().st_size,
                sha256=build.download.sha(target),
                zip_crc="pass",
                entries=count,
            )
        )
        print("Verified upload", name, flush=True)
    installer = DEPLOY / "Conda_installer/Miniforge3-26.9.4-2-Linux-x86_64.sh"
    assert (
        build.download.sha(installer)
        == "bbaf16b3897da24c4be50315934ba74848f617b4495982841d6a0a60e0edbbdf"
    )
    for source, name in [
        (installer, installer.name),
        (DEPLOY / "install_all_offline.sh", "install_all_offline.sh"),
        (DEPLOY / "OFFLINE_README.txt", "README.txt"),
    ]:
        if source.suffix == ".sh" and source != installer:
            (out / name).write_text(source.read_text(), encoding="utf-8", newline="\n")
        elif not (out / name).exists():
            shutil.copy2(source, out / name)
        records.append(
            dict(
                name=name, bytes=(out / name).stat().st_size, sha256=build.download.sha(out / name)
            )
        )
    # Bash parser is available through local Git for Windows; this is syntax,
    # not a claim that Linux/GPU installation has been executed.
    bash = Path("C:/tools/Git/bin/bash.exe")
    scripts = [out / "install_all_offline.sh"] + [
        DEPLOY / n / "install.sh"
        for n in [
            "BSR_offline_conda_tf25",
            "BSR_offline_conda_defenses",
            "BSR_offline_tf25",
            "BSR_offline_defenses",
        ]
    ]
    for script in scripts:
        assert b"\r\n" not in script.read_bytes()
        subprocess.run([str(bash), "-n", str(script)], check=True)
    report = dict(
        date="2026-12-03",
        files=records,
        total_bytes=sum(r["bytes"] for r in records),
        checks=dict(
            archive_crc="pass",
            bash_syntax="pass",
            new_download_sha256="matched official conda-forge / PyPI metadata",
            conda_offline_explicit_dry_run="pass for both environments; Windows micromamba, Linux target",
            defense_pip_dependency_closure="pass for Linux CPython 3.10",
        ),
        unavailable=["PAM original BSR-compatible 3-path implementation and predictor weights"],
        not_tested=[
            "installation on the rental server",
            "GPU execution on the rental server",
            "full remaining-table 1000-image experiments",
        ],
    )
    reportfile = out / "VERIFY_LOCAL.json"
    reportfile.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    records.append(dict(name=reportfile.name, sha256=build.download.sha(reportfile)))
    (out / "SHA256SUMS").write_text(
        "".join(r["sha256"] + "  " + r["name"] + "\n" for r in records),
        encoding="utf-8",
        newline="\n",
    )
    print("UPLOAD_FOLDER_READY", out.resolve(), report["total_bytes"], flush=True)


if __name__ == "__main__":
    main()
