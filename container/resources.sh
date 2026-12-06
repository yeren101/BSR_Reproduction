#!/usr/bin/env bash
# 中文阅读说明：只准备数据和权重，不启动GPU实验；已有资源可挂载复用。
# paper、defenses、paired分别对应论文资源、防御权重和生成/分割模型。
# CUDA_VISIBLE_DEVICES=-1仅对当前资源整理进程生效。

set -euo pipefail
export CUDA_VISIBLE_DEVICES=-1
cd "${BSR_PROJECT:-/opt/bsr/project}"
workspace="${BSR_WORKSPACE:-/home/jovyan/work/bsr}"
tf="$workspace/envs/bsr-tf25/bin/python"
subjects="$workspace/envs/bsr-subjects/bin/python"
case "${1:-help}" in
  paper)
    [[ -x "$tf" ]] || { echo 'Run setup core first'; exit 1; }
    if [[ -f assets/dev_data/val_rs.csv && -f assets/models/adv_inception_v3_rename.ckpt.index && -f assets/models/ens_adv_inception_resnet_v2_rename.ckpt.index ]]; then
        echo 'Reusing canonical mounted/downloaded assets; validating below.'
    else
        "$tf" -u scripts/download_assets.py --kind all
        "$tf" scripts/integrate_assets.py
    fi
    "$tf" scripts/assets.py --subset 10
    "$tf" scripts/prepare_code.py;;
  defenses)
    [[ -x "$tf" ]] || { echo 'Run setup core first'; exit 1; }
    if [[ -f assets/defenses/hgd/denoise_rex_001.ckpt && -f assets/defenses/nrp/NRP.pth && -f assets/defenses/nips_r3/vgg_16.ckpt ]]; then
        echo 'Reusing existing author defense weights; missing files will fail validation/evaluation.'
    else
        "$tf" -u scripts/fetch_defense_assets.py
    fi
    [[ -f assets/defenses/rs/checkpoint_sigma0.50.pth.tar ]] || "$tf" -u scripts/fetch_rs_checkpoint.py
    "$tf" scripts/prepare_defenses.py
    "$tf" scripts/prepare_nips_weights.py;;
  paired)
    [[ -x "$subjects" ]] || { echo 'Run setup paired first'; exit 1; }
    "$subjects" -u scripts/prepare_paired_models.py;;
  *) echo 'resources paper | defenses | paired (downloads data/weights into the workspace volume)' ;;
esac
