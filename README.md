# BSR_Reproduction

BSR（CVPR 2024）论文复现与主体位置/背景配对实验的中文注释 Notebook 容器。包含5份Notebook、固定依赖配置、模型与数据下载脚本，以及结果导出工具。

原论文：*Boosting Adversarial Transferability by Block Shuffle and Rotation*。原作者代码：[Trustworthy-AI-Group/BSR](https://github.com/Trustworthy-AI-Group/BSR)。本项目为独立复现整理，非作者官方发布。

## 快速验证

推荐Linux x86_64。Docker必须已安装；GPU任务另需宿主机NVIDIA驱动和NVIDIA Container Toolkit。Windows可先在Docker Desktop的Linux容器模式做静态验证，GPU能力以实际主机为准。

```bash
git clone https://github.com/yeren101/BSR_Reproduction.git
cd BSR_Reproduction
docker build --platform linux/amd64 -t bsr-notebook:local .
docker run --rm bsr-notebook:local verify
```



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

## 导出并下载全部生成数据

先等实验停止写入，然后执行：

```bash
docker exec bsr-notebook python /opt/bsr/container/export_results.py
mkdir -p download
docker cp bsr-notebook:/home/jovyan/work/bsr/exports/. ./download/
```

导出含结果、逐图记录、配对原始/合成图、mask和裁切旋转示例（以实际存在的输出为准），排除预训练权重与环境缓存。内含逐文件MANIFEST，外有SHA256。容器未运行时可挂载同一命名卷复制，详见 `README.txt`。磁盘不足时可使用 `--stdout` 流式导出，避免在服务器再生成一份大归档。

