#!/usr/bin/env bash
# 中文阅读说明：在当前shell找到已有Conda，缺失时才按脚本约定准备。
# 该脚本通常需要source，目的是让后续命令可调用conda。

# Source this file to locate Conda or install the official Miniforge distribution.
bsr_ensure_conda() {
  if command -v conda >/dev/null 2>&1; then return 0; fi
  local prefix
  for prefix in "${HOME}/miniforge3" "${HOME}/miniconda3" "${HOME}/anaconda3" /opt/conda /opt/miniconda3 /usr/local/miniconda3; do
    if [ -x "$prefix/bin/conda" ] && [ -f "$prefix/etc/profile.d/conda.sh" ]; then
      source "$prefix/etc/profile.d/conda.sh"
      conda --version
      return 0
    fi
  done
  if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != x86_64 ]; then
    echo 'This legacy TensorFlow environment requires Linux x86_64.' >&2
    return 1
  fi
  prefix="${BSR_CONDA_INSTALL_PREFIX:-${HOME}/miniforge3}"
  if [ -e "$prefix" ]; then
    echo "Conda is unavailable but $prefix already exists. Inspect it first; no files were overwritten." >&2
    return 1
  fi
  local project installer_dir filename url
  project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  installer_dir="$project/downloads/installers"
  mkdir -p "$installer_dir"
  filename=Miniforge3-Linux-x86_64.sh
  url="https://github.com/conda-forge/miniforge/releases/latest/download/$filename"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --connect-timeout 20 --retry 2 "$url" -o "$installer_dir/$filename" || return 1
    curl -fL --connect-timeout 20 --retry 2 "$url.sha256" -o "$installer_dir/$filename.sha256" || return 1
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$installer_dir/$filename" "$url" || return 1
    wget -O "$installer_dir/$filename.sha256" "$url.sha256" || return 1
  else
    echo 'Install curl or wget first.' >&2
    return 1
  fi
  (cd "$installer_dir" && sha256sum -c "$filename.sha256") || return 1
  bash "$installer_dir/$filename" -b -p "$prefix" || return 1
  source "$prefix/etc/profile.d/conda.sh"
  conda --version
}
bsr_ensure_conda
