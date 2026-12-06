# BSR_Reproduction

BSR（CVPR 2024）论文复现与主体位置/背景配对实验的中文注释 Notebook 容器。包含5份Notebook、固定依赖配置、模型与数据下载脚本，以及结果导出工具。

原论文：*Boosting Adversarial Transferability by Block Shuffle and Rotation*。原作者代码：[Trustworthy-AI-Group/BSR](https://github.com/Trustworthy-AI-Group/BSR)。本项目为独立复现整理，非作者官方发布。

## 镜像包含什么

- JupyterLab、中文详注源码和00-04 Notebook。
- core / defense / paired 三套独立环境的锁定依赖与按需下载入口。
- 不包含模型权重、数据集、已生成图像或预填攻击结果。只有一个修复旧TF依赖用的小型keras-nightly wheel。
- 深度学习环境在首次执行 `setup` 时下载创建，**并非全部预装**。静态检查通过也不代表GPU或ASR实验通过。

## 快速验证

推荐Linux x86_64。Docker必须已安装；GPU任务另需宿主机NVIDIA驱动和NVIDIA Container Toolkit。Windows可先在Docker Desktop的Linux容器模式做静态验证，GPU能力以实际主机为准。

```bash
git clone https://github.com/yeren101/BSR_Reproduction.git
cd BSR_Reproduction
docker build --platform linux/amd64 -t bsr-notebook:local .
docker run --rm bsr-notebook:local verify
```

GitHub Actions成功发布后，可改用镜像：

```bash
docker pull ghcr.io/yeren101/bsr_reproduction:latest
docker tag ghcr.io/yeren101/bsr_reproduction:latest bsr-notebook:local
```

首次GHCR发布的包可能仍是私有。若出现 `denied`，仓库所有者需在 GitHub个人主页 → Packages → 对应包 → Package settings 检查可见性；也可先从源码构建。不要把“源码仓库公开”当作镜像已经允许匿名拉取。

## 启动Notebook并保存全部结果

以下命令在Bash终端执行。命名卷保存环境、缓存、模型、输入和结果，容器退出后仍保留。

```bash
docker volume create bsr-workspace
docker run --rm --name bsr-notebook -p 127.0.0.1:8888:8888 \
  -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:local lab
```

使用日志中的带token链接访问。租赁服务器可通过 `ssh -L 8888:127.0.0.1:8888 -p SSH端口 root@服务器地址` 转发到本机。

## 按需创建环境和下载资源

另开终端执行，需要联网或相应缓存。三个环境相互独立，避免升级旧TensorFlow依赖。

```bash
docker run --rm -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:local setup core
docker run --rm -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:local resources paper
# 只有运行相应实验时才需准备后两套环境和资源
docker run --rm -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:local setup defense
docker run --rm -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:local resources defenses
docker run --rm -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:local setup paired
docker run --rm -e HF_ENDPOINT=https://hf-mirror.com \
  -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:local resources paired
```

core：Python3.8.18、TF2.5、CUDA11.2、cuDNN8.1。defense：Python3.10、Torch2.4.1。paired：Python3.10、Torch2.5.1+cu121、Transformers4.46.3、Diffusers0.32.2，固定SDXL-Turbo / GroundingDINO / SAM2.1版本。其余精确版本见 `container/` 锁定清单。

先 `setup core`，再做不依赖分类器权重的真实算子验证：

```bash
docker run --rm -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:local verify --cpu
docker run --rm --gpus all -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:local verify --gpu
```

启动GPU版Notebook时，在 `docker run` 中额外加 `--gpus all`。GPU仍有实验运行时不要并行启动新的攻击任务。

## Notebook阅读顺序

| 文件前缀 | 内容 |
|---|---|
| 00 | 静态检查、环境准备、CPU/GPU算子检查 |
| 01 | 作者BSR变换、梯度优化与小样本示例 |
| 02 | 原论文表格、组合与防御评测 |
| 03 | 白底偏置 / 白底居中放大 / 相关背景的配对实验 |
| 04 | 完成状态、缺口检查和完整数据导出 |

所有长任务默认关闭，按Notebook说明开启对应 `RUN_*`。03详注版默认100个主体、每象限25个；仍支持500或1000选项，必须使用相应独立数据目录和审核。原始protocol模板保留1000/250，因此静态verify显示1000，不等于03已实际运行1000张。

## 导出并下载全部生成数据

先等实验停止写入，然后执行：

```bash
docker exec bsr-notebook python /opt/bsr/container/export_results.py
mkdir -p download
docker cp bsr-notebook:/home/jovyan/work/bsr/exports/. ./download/
```

导出含结果、逐图记录、配对原始/合成图、mask和裁切旋转示例（以实际存在的输出为准），排除预训练权重与环境缓存。内含逐文件MANIFEST，外有SHA256。容器未运行时可挂载同一命名卷复制，详见 `README.txt`。磁盘不足时可使用 `--stdout` 流式导出，避免在服务器再生成一份大归档。

## 复现边界

默认BSR为ε=16（uint8尺度）、10轮、步长1.6、动量1、2×2块、20副本。实际入口使用源模型干净预测作攻击标签，评测使用真实标签。官方代码的旋转分布与论文文字有差异，见配置及Notebook，不宣称所有细节严格等价。

PAM缺口没有用自造方法补齐；组合/集成/防御的已披露补充协议也不等于官方未公开实现。仓库不内置实测ASR，`project/configs/paper_asr.json` 是论文参考值。

本地历史验证范围见 `LOCAL_VALIDATION_20261206.json`：本机没有Docker daemon，未在本机执行Linux容器启动、完整安装、GPU与正式ASR。GitHub Actions会构建容器并运行静态验证，仍不代表GPU实验通过。

## 目录与发布

`Dockerfile`、`container/`、`project/`、`notebooks/`、`tests/`、`tools/` 可独立构建。详注阅读入口见 `代码阅读指南.txt`，操作细节见 `README.txt`。

main分支更新时自动构建、静态验证并发布GHCR的 `latest` 与提交SHA标签。发布 `v*` Git标签后还会生成GitHub Release及Docker可加载归档。流程见 [发布说明](docs/PUBLISHING.md)。来源及许可证保留见 [第三方来源](THIRD_PARTY_NOTICES.md)。
