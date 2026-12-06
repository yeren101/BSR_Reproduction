# 第三方源码与许可说明

本仓库是多来源复现整理，不对全部第三方内容统一重新授权。保留各源码自带许可与版权；未随当前快照提供许可文件的条目不自动视为MIT。模型和数据按其来源条款下载，不随镜像再分发。

BSR官方快照为 `Trustworthy-AI-Group/BSR@6ec37d9ef176cb962f6cc062733bf8dc118627b6`，原MIT许可保留于 `project/upstream/LICENSE`。

| 来源 | 固定提交 | 本地许可文件 |
|---|---|---|
| [JHL-HUST/Admix](https://github.com/JHL-HUST/Admix) | `db15db912371add46e1202450b556d858a257ba0` | 当前快照未提供；见来源仓库 |
| [JHL-HUST/SI-NI-FGSM](https://github.com/JHL-HUST/SI-NI-FGSM) | `4464fcd55b5f0a109f7c0190819856d449cc01b5` | 当前快照未提供；见来源仓库 |
| [dongyp13/Translation-Invariant-Attacks](https://github.com/dongyp13/Translation-Invariant-Attacks) | `c3ae1ba061ff19cd12a1345edf6fc13c1d26b002` | project/vendor/Translation-Invariant-Attacks/LICENSE |
| [jpzhang1810/PAM](https://github.com/jpzhang1810/PAM) | `2f656d02266cc67fce8860d4aa5213cd5bad9020` | 当前快照未提供；见来源仓库 |
| [Trustworthy-AI-Group/TransferAttack](https://github.com/Trustworthy-AI-Group/TransferAttack) | `ae960f546a907a193931a2df12afd0f3fef2e0a5` | project/vendor/TransferAttack/LICENSE、project/vendor/TransferAttack/defense/hgd/LICENSE.txt |
| [Muzammal-Naseer/NRP](https://github.com/Muzammal-Naseer/NRP) | `741c895626dbd4665f02ef256bac9194f79489d7` | project/vendor/NRP/LICENSE |
| [locuslab/smoothing](https://github.com/locuslab/smoothing) | `78a4d949e4f627d000a78908e001f8ca66c92943` | 当前快照未提供；见来源仓库 |
| [anlthms/nips-2017](https://github.com/anlthms/nips-2017) | `72d09a627a7e0f5aaa9428774708123200bf76b7` | project/vendor/nips-2017/LICENSE |
| [lfz/Guided-Denoise](https://github.com/lfz/Guided-Denoise) | `8881ab768d16eaf87342da4ff7dc8271e183e205` | project/vendor/Guided-Denoise/nips_deploy/LICENSE.txt |
| [cihangxie/NIPS2017_adv_challenge_defense](https://github.com/cihangxie/NIPS2017_adv_challenge_defense) | `d7a72be773aa459d60732f83a6735de45c23273c` | project/vendor/Randomization/LICENSE |
| [facebookarchive/adversarial_image_defenses](https://github.com/facebookarchive/adversarial_image_defenses) | `55bf56ddb017535fb6630a746c6f946202336052` | project/vendor/JPEG/LICENSE |
| [zihaoliu123/Feature-Distillation-DNN-Oriented-JPEG-Compression-Against-Adversarial-Examples](https://github.com/zihaoliu123/Feature-Distillation-DNN-Oriented-JPEG-Compression-Against-Adversarial-Examples) | `b5d523397157f6b9f561b88a79726efeec26e98f` | project/vendor/FD/LICENSE |
| [mzweilin/EvadeML-Zoo](https://github.com/mzweilin/EvadeML-Zoo) | `4dbeee04874a836f79782802b2bf8a8612a2a86f` | project/vendor/FeatureSqueezing/LICENSE |
| [cihangxie/DI-2-FGSM](https://github.com/cihangxie/DI-2-FGSM) | `10ffd9b9e94585b6a3b9d6858a9a929dc488fc02` | project/vendor/DIM/LICENSE |

Jupyter基础镜像固定digest见Dockerfile，第三方Python依赖依据各发行包的许可。keras-nightly wheel仅为旧环境兼容依赖，其内含元数据与许可保持原样。
源码完整来源及文件hash：`project/configs/vendor_sources.json`。
