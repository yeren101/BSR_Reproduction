BSR Notebook 容器中文详注版（2026-12-06，Linux amd64）

详注版新增：53个Python入口/辅助文件的中文阅读说明，核心算法逐段解释，
压缩的一行语句已展开排版。5份Notebook均含阅读提示和单元内注释。
先打开project/代码阅读指南.txt，再按00至04查看Notebook。第三方原始源码不改写。

这是独立整理的复现工程，不覆盖原BSR_reproduction，也不会连接或修改原租赁服务器。
镜像内有JupyterLab、5个中文注释Notebook、复现源码、锁定配置、完整环境准备与
资源下载脚本。没有模型权重、数据集、已生成的对抗图或预填ASR结果。
只内置一个用于解决旧依赖缺失的keras-nightly Python安装wheel；它不是模型权重。

重要状态：Jupyter界面已经在基础镜像中；core/defense/paired深度学习环境由setup命令
在容器内按需下载并创建，不能把“包含下载代码”误称为“全部环境已预装”。
CPU静态验证不需要下载模型或安装上述三套环境；实际BSR、GPU检查与ASR需要相应
环境、驱动、输入和权重。首次setup需要联网或可用缓存，模型下载也可能受来源限流。

一、交付文件
  dist/commented_20261206/bsr-notebook-2026-12-06-commented.docker.tar.gz：真正的Docker可加载镜像归档。
  dist/commented_20261206/*.sha256：归档SHA256校验。
  dist/commented_20261206/IMAGE_PROVENANCE.json：基础镜像digest、image ID、应用文件hash及验证范围。
  dist/commented_20261206/00_静态检查执行记录.ipynb：在本地Windows执行过的静态验证Notebook记录。
  Dockerfile、project/、container/、notebooks/、tools/：可独立查看/重新构建的工程。

基础镜像固定为Jupyter Project的Linux amd64镜像：
  jupyter/base-notebook@sha256:6bf7e6e661508753977143021abddfbe3bd36229641543c9b029cd00dd4e7e0c
镜像tag：bsr-notebook:2026-12-06-commented

二、导入与CPU快速验证（在装有Docker的机器执行）
  docker load -i bsr-notebook-2026-12-06-commented.docker.tar.gz
  docker run --rm bsr-notebook:2026-12-06-commented verify

预期静态检查PASS、5个Notebook、paired_subjects=1000、per_quadrant=250、
ASR_computed=false。它验证的是代码/配置/Notebook结构，不是分类器攻击成功率。
Docker不存在时，应先在实际运行机器配置Docker；本交付不自动修改宿主机软件。

三、启动Notebook界面（先用CPU模式也可）
  docker volume create bsr-workspace
  docker run --rm --name bsr-notebook -p 127.0.0.1:8888:8888 \
    -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:2026-12-06-commented lab

从终端复制带token的Jupyter链接，用浏览器打开。没有关闭鉴权或设置公开固定密码。
默认用户为UID1000，不使用--privileged。退出用Ctrl+C；命名卷里的Notebook编辑、
环境、缓存、输入、结果仍保留。不要在下载完整验证前删除bsr-workspace卷。
若运行于租赁服务器，可通过SSH端口转发访问：
  ssh -p SSH端口 -L 8888:127.0.0.1:8888 root@服务器地址
然后在本地浏览器打开http://127.0.0.1:8888并使用容器日志的token。

四、环境准备（可在00 Notebook中开启相应单元，也可在终端执行）
  docker run --rm -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:2026-12-06-commented setup core
  docker run --rm -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:2026-12-06-commented setup defense
  docker run --rm -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:2026-12-06-commented setup paired
  # 或 setup all，一次准备三套环境；不会自动下载模型。

core：Python3.8.18 / TensorFlow2.5 / CUDA11.2 / cuDNN8.1；原TF依赖锁定不被Jupyter
强行升级。专用ipykernel5.5.6独立安装，01 Notebook使用bsr-tf25内核。
defense：Python3.10 / torch2.4.1 / torchvision0.19.1及原防御依赖。
paired：Python3.10 / torch2.5.1+cu121 / torchvision0.20.1+cu121 / Transformers4.46.3 /
Diffusers0.32.2 / GroundingDINO与SAM2所需依赖。
Jupyter服务来自基础镜像的Python3.10，不混入TF环境的typing-extensions等旧依赖。
Conda采用固定explicit URL，无需重算环境解；pip完整版本锁见container/*.lock.txt。
专用内核注册信息也保存在卷的jupyter/目录，容器退出重建后仍可发现。

要复用已有离线wheel，可在setup命令额外加：
  --mount type=bind,src=宿主机BSR_deployment目录,target=/offline,readonly
bootstrap会读取该目录下的BSR_offline_tf25/packages、BSR_offline_defenses/packages、
BSR_offline_paired/packages等。未缓存的包/Notebook内核依赖仍可能需要联网。
环境只写入该容器的命名卷，不升级宿主机或其他容器环境。

五、真实CPU/GPU算子验证（不需要分类器权重）
  docker run --rm -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:2026-12-06-commented verify --cpu
  docker run --rm --gpus all -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:2026-12-06-commented verify --gpu
需要先完成setup core。此检查使用作者实际BSR变换，验证形状及梯度有限值；诊断只
用2份变换，不训练分类器、不计算ASR，不冒充20份变换的正式论文实验。
GPU验证需宿主机NVIDIA驱动、Docker及NVIDIA Container Toolkit；不在容器中装驱动。
原复现实验还在同一GPU运行时，仅做CPU静态检查，待GPU空闲再执行GPU任务。

六、模型与数据按需下载，或只读挂载已有资源
  docker run --rm -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:2026-12-06-commented resources paper
  docker run --rm -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:2026-12-06-commented resources defenses
  docker run --rm -v bsr-workspace:/home/jovyan/work/bsr bsr-notebook:2026-12-06-commented resources paired
对应core/paired环境需先准备。资源下载及权重整理隐藏GPU，只做下载/CPU整理。
paper为原1000张数据和8个TF checkpoint；defenses为作者HGD/NRP/RS/NIPS-r3资源；
paired为新生成/定位/分割模型，并下载固定SAM2源码。资源只保存到持久化卷，不在镜像里。
prepare_paired_models.py默认HF_ENDPOINT=https://hf-mirror.com，可用环境变量或
--endpoint覆盖；snapshot_download保留缓存并自动续传，固定revision不变。
SAM2只下载实际使用的.pt权重，不重复下载safetensors副本。GitHub源码地址不受HF镜像影响。
下载默认禁用Xet和hf_transfer，使用HTTP；--workers默认1、--retries默认3。
完整权重必须通过固定revision对应的官方LFS SHA256核对，缓存保留但不保证Xet未完成
分片能全部按HTTP续用。下载脚本兼容Python3.8；后续生成/分割仍需要Python3.10环境。

已有原assets可在lab启动命令加：
  --mount type=bind,src=宿主机BSR_reproduction/assets绝对路径,target=/inputs/assets,readonly
已有新生成模型可加：
  --mount type=bind,src=宿主机models/paired_subjects绝对路径,target=/inputs/paired_models,readonly
这些挂载同样加到setup/resources命令时才对那个容器实例可见。
分类器/防御权重文件以只读来源链接复用，元数据与生成输出写到卷中。
这些资源不复制进卷；后续容器必须保留同样的挂载，并保留来源目录。现有assets完整
时resources paper会验证并复用；如缺部分资源，应按错误提示补齐，不把缺失当作成功。
不能把宿主机Windows的site-packages直接挂到Linux环境当作依赖。

七、Notebook范围
00：CPU静态验证、核心环境准备、CPU/GPU算子验证；默认不下载、不运行GPU。
01：中文解释及固定作者BSR函数源码、实际优化代码展示、5张真实输入的BSR小实验。
02：论文表1与剩余表格、防御环境/资源、完整矩阵与OOM跳过入口。
03：三组配对默认每组100张、每象限25张；生成、分割、审核、12组BSR/48项ASR。
04：读取真实完成/缺口状态，完整导出结果与生成数据。
正式实验单元默认关闭，避免Run All误触发长任务；将对应RUN_*变量设True才执行。
ASR来自实际逐图预测，无任何预填或捏造的实验输出。configs/paper_asr.json仅保存
论文参考值，不是容器实测结果。PAM缺口仍保留，未确认的组合/防御
细节沿用已披露的用户授权设置，不宣称全部与作者未公开配方严格等价。

八、数据、结果及导出
容器内持久化根目录：/home/jovyan/work/bsr
原论文结果：runs/remaining_full_v3；新增配对：runs/paired_bsr_100（1000张模式使用paired_bsr_1000）。
派生图、mask、原始生成图、联系表：assets/paired_bsr_100；旋转裁切示例：samples。
导出不会打包预训练权重或环境缓存：
  docker exec bsr-notebook python /opt/bsr/container/export_results.py
归档、内部逐文件MANIFEST与外部SHA256在卷的exports/中；只生成一份归档。
空间不足可用--stdout流式导出；只在实验停止写入后导出，发现文件变化会报错并留下
.partial，而不会生成成功归档或伪造校验。已有结果不自动删除。
示例导出到宿主机当前目录（在Bash中）：
  docker run --rm -v bsr-workspace:/home/jovyan/work/bsr \
    -v "$PWD":/download bsr-notebook:2026-12-06-commented \
    bash -c 'cp -a /home/jovyan/work/bsr/exports/. /download/'

九、重新构建与验证范围
  docker build --platform linux/amd64 -t bsr-notebook:2026-12-06-commented .
tools/build_portable_image.py还可从固定基础镜像层直接组装docker-load格式归档；
它不伪称执行过Dockerfile RUN。基础层压缩digest及解压diff_id逐层核对，应用层
owner/权限显式设置。交付镜像与Dockerfile实现相同的代码/配置叠加和入口。
镜像不依赖交付者的绝对Windows路径；运行时所有下载内容都进入容器卷。

本机没有Docker daemon或已安装WSL发行版，因此没有运行Docker容器/GPU测试。
已做的检查见dist/commented_20261206/VALIDATION.json，包括Notebook执行、Windows上的真实TF2.5 CPU
BSR算子/梯度检查、语法、资源排除、官方基础
镜像校验及镜像归档独立验证。Docker启动/完整依赖安装/真实GPU/论文ASR需接收者
在相应主机验证。交付归档是真实镜像文件，并非仅一个Dockerfile。

基础镜像及接口依据：
https://jupyter-docker-stacks.readthedocs.io/en/latest/using/selecting.html
https://docs.docker.com/reference/cli/docker/image/load/
https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html

十、详注版更新说明
03 Notebook默认N_SUBJECTS=100，25类各4个主体，每象限25张。
总计300张干净图、1200张对抗图、48项ASR（12白盒、36迁移）。
1000张选项及其原始protocol.json保持可用，静态verify仍会报告该原始配置。
可从03调整N_SUBJECTS选择100、500或1000，之后需要使用对应的新数据目录和审核。

新版Notebook文件名带“中文详注版”，已有持久化卷不会覆盖用户编辑的旧文件。
如果Notebook列表同时有新旧版本，请打开带此后缀的文件。
只加注释与排版也会改变源码文件哈希，旧run的断点协议检查可能拒绝续跑。
请用旧镜像完成已有未结束任务；新实验使用新镜像与独立输出目录。
没有改变BSR扰动预算、迭代次数、模型权重或数值计算。

重新生成Notebook：python tools/build_notebooks.py（会附加阅读注释）。
所有Python注释与格式整理均检查可执行AST未变；源码校验依据见dist/commented_20261206/VALIDATION.json。
