# 中文阅读说明：容器静态与可选算子核验
# 输入/输出：默认检查Notebook、Python语法和JSON；显式--cpu/--gpu才运行TF。
# 核对重点：静态PASS不表示GPU可用、环境安装完成或论文ASR复现成功。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Static code/Notebook check by default; optional real TF CPU/GPU operator check."""
import argparse, ast, json, os, subprocess, sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group()
    g.add_argument("--cpu", action="store_true")
    g.add_argument("--gpu", action="store_true")
    a = p.parse_args()
    app = Path(os.environ.get("BSR_APP", "/opt/bsr"))
    project = Path(os.environ.get("BSR_PROJECT", app / "project"))
    notebooks = list((app / "notebooks").glob("*.ipynb"))
    if len(notebooks) != 5:
        raise ValueError("Expected five annotated notebooks")
    import nbformat

    for path in notebooks:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type == "code":
                ast.parse(cell.source)
    for path in (project / "scripts").glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"))
    for path in (project / "configs").rglob("*.json"):
        json.loads(path.read_text(encoding="utf-8"))
    protocol = json.loads((project / "configs/paired_bsr/protocol.json").read_text())
    assert protocol["n"] == 1000 and protocol["per_quadrant"] == 250
    assert len(protocol["source_models"]) == len(protocol["target_models"]) == 4
    report = dict(
        static_checks="PASS",
        notebooks=len(notebooks),
        models_bundled=False,
        ASR_computed=False,
        paired_subjects=1000,
        per_quadrant=250,
    )
    print(json.dumps(report, indent=2), flush=True)
    if a.cpu or a.gpu:
        workspace = Path(os.environ.get("BSR_WORKSPACE", "/home/jovyan/work/bsr"))
        python = workspace / "envs/bsr-tf25/bin/python"
        if not python.exists():
            raise SystemExit("Prepare the environment first: image setup core")
        env = dict(os.environ, LD_LIBRARY_PATH=str(python.parent.parent / "lib"))
        if a.cpu:
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        subprocess.run(
            [str(python), str(app / "container/operator_check.py"), *(["--gpu"] if a.gpu else [])],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
