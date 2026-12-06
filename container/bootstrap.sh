#!/usr/bin/env bash
# 中文阅读说明：按core/defense/paired创建隔离环境，避免新Torch依赖覆盖旧TF。
# Conda使用explicit清单，pip使用版本锁；安装与下载属于显式操作。
# flock阻止同一持久化卷并发安装，pip check后才写环境完成标志。

set -euo pipefail
profile="${1:-core}"
case "$profile" in core|defense|paired|all) ;; *) echo 'bootstrap core|defense|paired|all'; exit 2;; esac
project="${BSR_PROJECT:-/opt/bsr/project}"
workspace="${BSR_WORKSPACE:-/home/jovyan/work/bsr}"
mkdir -p "$workspace/envs" "$workspace/logs"
export CONDA_ENVS_PATH="$workspace/envs" CONDA_PKGS_DIRS="$workspace/pkgs"
export CONDA_REMOTE_READ_TIMEOUT_SECS=180 CONDA_REMOTE_CONNECT_TIMEOUT_SECS=30
exec 9>"$workspace/.bootstrap.lock"
flock -n 9 || { echo 'Another environment setup is active.'; exit 1; }

install_profile() {
    local kind="$1" name spec lock
    case "$kind" in
      core) name=bsr-tf25; spec=core-conda.explicit; lock=core-py38.lock.txt;;
      defense) name=bsr-defenses; spec=py310-conda.explicit; lock=defense-py310.lock.txt;;
      paired) name=bsr-subjects; spec=py310-conda.explicit; lock=paired-py310.lock.txt;;
    esac
    local prefix="$workspace/envs/$name"
    if [[ ! -x "$prefix/bin/python" ]]; then
        # Explicit URLs avoid a slow/new solver changing the Python/CUDA selection.
        conda create -y -p "$prefix" --file "/opt/bsr/container/$spec"
    fi
    local links=(--find-links "$project/vendor/wheels")
    for folder in /offline/BSR_offline_tf25/packages /offline/BSR_offline_defenses/packages /offline/BSR_offline_paired/packages /offline/BSR_paired_incremental/new_packages; do
        [[ ! -d "$folder" ]] || links+=(--find-links "$folder")
    done
    if [[ "$kind" = paired ]]; then
        "$prefix/bin/python" -m pip install --no-build-isolation "${links[@]}" --extra-index-url https://download.pytorch.org/whl/cu121 -r "/opt/bsr/container/$lock"
    else
        "$prefix/bin/python" -m pip install --no-build-isolation "${links[@]}" -r "/opt/bsr/container/$lock"
    fi
    if [[ "$kind" = core ]]; then
        "$prefix/bin/python" -m pip install "${links[@]}" -c /opt/bsr/container/core-py38.lock.txt -r /opt/bsr/container/kernel-py38.lock.txt
        "$prefix/bin/python" -m ipykernel install --prefix "$workspace/jupyter" --name bsr-tf25 --display-name 'BSR TensorFlow 2.5 (Python 3.8)'
        "$prefix/bin/python" - "$prefix" "$workspace/jupyter/share/jupyter/kernels/bsr-tf25/kernel.json" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[2])
cfg=json.loads(p.read_text());cfg['env']={'LD_LIBRARY_PATH':sys.argv[1]+'/lib'};p.write_text(json.dumps(cfg,indent=2))
PY
        (cd "$project" && "$prefix/bin/python" scripts/prepare_code.py)
    fi
    "$prefix/bin/python" -m pip check
    "$prefix/bin/python" -m pip freeze > "$workspace/logs/$name.freeze.txt"
    touch "$prefix/BSR_SETUP_COMPLETE"
    echo "ENV_READY=$name"
}
if [[ "$profile" = all ]]; then
    for kind in core defense paired; do install_profile "$kind"; done
else
    install_profile "$profile"
fi
