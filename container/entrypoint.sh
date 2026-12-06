#!/usr/bin/env bash
# 中文阅读说明：容器入口：把数据、结果、环境和Notebook连接到持久化workspace。
# 只读挂载的权重以符号链接复用；已有Notebook不覆盖，保护用户改动。
# 新详注版文件名不同，可在旧卷内与旧Notebook并存。

set -euo pipefail
project="${BSR_PROJECT:-/opt/bsr/project}"
workspace="${BSR_WORKSPACE:-/home/jovyan/work/bsr}"
mkdir -p "$workspace" "$workspace/notebooks" "$workspace/envs"
for folder in assets runs samples exports downloads validation models; do
    mkdir -p "$workspace/$folder"
    if [[ ! -e "$project/$folder" ]]; then ln -s "$workspace/$folder" "$project/$folder"; fi
done
# Resources mounted below /inputs are never modified; derived files go to workspace.
if [[ -d /inputs/assets/dev_data && ! -e "$workspace/assets/dev_data" ]]; then
    ln -s /inputs/assets/dev_data "$workspace/assets/dev_data"
fi
# Weight files may be linked, but metadata/output directories must remain writable.
/opt/conda/bin/python - "$workspace" <<'PY'
from pathlib import Path
import sys
work=Path(sys.argv[1])
for name in ['models','defenses']:
    source=Path('/inputs/assets')/name;target=work/'assets'/name
    if not source.exists():continue
    for path in source.rglob('*'):
        if not path.is_file():continue
        filename=path.name.lower()
        if not ('.ckpt' in filename or filename.endswith(('.pt','.pth','.pth.tar'))):continue
        dest=target/path.relative_to(source);dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():dest.symlink_to(path)
PY
if [[ -d /inputs/paired_models && ! -e "$workspace/models/paired_subjects" ]]; then
    ln -s /inputs/paired_models "$workspace/models/paired_subjects"
fi
for notebook in /opt/bsr/notebooks/*.ipynb; do
    [[ -e "$workspace/notebooks/${notebook##*/}" ]] || cp "$notebook" "$workspace/notebooks/"
done
export CONDA_ENVS_PATH="$workspace/envs" CONDA_PKGS_DIRS="$workspace/pkgs"
export JUPYTER_PATH="$workspace/jupyter/share/jupyter${JUPYTER_PATH:+:$JUPYTER_PATH}"
case "${1:-lab}" in
  lab)
    exec jupyter lab --ip=0.0.0.0 --no-browser --port=8888 --notebook-dir="$workspace/notebooks";;
  setup)
    shift; exec bash /opt/bsr/container/bootstrap.sh "${1:-core}";;
  verify)
    shift; exec /opt/conda/bin/python /opt/bsr/container/verify.py "$@";;
  resources)
    shift; exec bash /opt/bsr/container/resources.sh "${1:-help}";;
  *) exec "$@";;
esac
