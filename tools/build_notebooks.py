# 中文阅读说明：Notebook源码生成器
# 输入/输出：将阅读说明、参数开关和真实脚本调用写成5份Notebook。
# 核对重点：默认所有下载、安装与GPU运行开关关闭，避免打开文件就触发实验。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Generate clean, annotated notebooks from the isolated source snapshot."""
import ast, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(text):
    return dict(cell_type="markdown", metadata={}, source=text.strip())


def code(text):
    return dict(
        cell_type="code", metadata={}, execution_count=None, outputs=[], source=text.strip()
    )


def save(name, cells, kernel="python3"):
    nb = dict(
        nbformat=4,
        nbformat_minor=5,
        metadata=dict(
            kernelspec=dict(
                name=kernel,
                display_name="BSR TensorFlow 2.5" if kernel == "bsr-tf25" else "Python 3",
                language="python",
            ),
            language_info=dict(name="python"),
        ),
        cells=cells,
    )
    for i, c in enumerate(cells):
        c["id"] = "cell-%03d" % i
    (ROOT / "notebooks" / name).write_text(
        json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )


COMMON = """# 所有路径以容器内隔离项目为基准；输出写入持久化 workspace。
import os, sys, json, subprocess
from pathlib import Path
ROOT = Path(os.environ.get("BSR_PROJECT", "/opt/bsr/project"))
APP = ROOT.parent
WORK = Path(os.environ.get("BSR_WORKSPACE", "/home/jovyan/work/bsr"))
def run(args):
    print("执行:", " ".join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), cwd=ROOT, check=True)
def tf_run(script, *args):
    run(["conda", "run", "--no-capture-output", "-n", "bsr-tf25", "python", ROOT/"scripts"/script, *args])
"""


def main():
    save(
        "00_开始与快速验证_中文详注版.ipynb",
        [
            md(
                """# BSR：从可检查代码到正式实验
本镜像内置Jupyter与代码，不内置模型、数据或深度学习环境。核心/防御/配对环境由脚本按需下载，彼此隔离。
默认执行本Notebook只做静态验证，不下载资源、不申请GPU、不计算ASR。
1. 运行静态检查；2. 准备core环境；3. 无模型CPU/GPU算子检查；4. 挂载或下载资源后运行正式Notebook。
模型缺失、CUDA不可用、PAM缺口都不会被伪造的结果替代。"""
            ),
            code(COMMON),
            code(
                """# 检查Notebook、源代码、配置结构。通过不等于GPU或ASR复现成功。
run([sys.executable, APP/"container/verify.py"])
protocol = json.loads((ROOT/"configs/paired_bsr/protocol.json").read_text())
assert protocol["n"] == 1000 and protocol["per_quadrant"] == 250
print("原始可选规模:", protocol["n"], "个主体；新增实验默认100张，见03。")"""
            ),
            md(
                """## 环境准备
`core`=TF2.5/Python3.8/CUDA11.2/cuDNN8.1；`defense`=PyTorch2.4.1；`paired`=PyTorch2.5.1+cu121、SDXL/GroundingDINO/SAM2依赖。
首次准备会下载依赖，可能耗时；`all`准备三套。已有离线wheel可挂载到`/offline`，基础Conda包存入workspace以便复用。
容器依赖宿主机NVIDIA驱动与Container Toolkit；容器中的下载脚本不能替代宿主机驱动。"""
            ),
            code(
                """# 改为True才创建/安装核心环境。不会自动下载分类器权重。
PREPARE_CORE = False
if PREPARE_CORE:
    run(["bash", APP/"container/bootstrap.sh", "core"])
else:
    print("未运行环境安装。")"""
            ),
            code(
                """# 这是真实作者BSR的算子与梯度检查，但不加载分类器，也不输出ASR。
CHECK_CPU_OPERATOR = False
CHECK_GPU_OPERATOR = False
if CHECK_CPU_OPERATOR:
    run([sys.executable, APP/"container/verify.py", "--cpu"])
if CHECK_GPU_OPERATOR:
    run([sys.executable, APP/"container/verify.py", "--gpu"])
if not CHECK_CPU_OPERATOR and not CHECK_GPU_OPERATOR:
    print("未运行TF算子检查；静态检查与GPU验证状态分开记录。")"""
            ),
            md(
                """准备core完成后，可打开01并选择“BSR TensorFlow 2.5”内核。02涵盖论文表格，03是新增配对实验，04检查及导出结果。
原服务器实验仍占用GPU时，只执行静态检查；不要并行启动新GPU任务。"""
            ),
        ],
    )
    source = (ROOT / "project/upstream/mi_bsr.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = "\n\n".join(
        ast.get_source_segment(source, n)
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ["get_length", "shuffle", "shuffle_rotate", "BSR"]
    )
    save(
        "01_BSR算法与单组实验_中文详注版.ipynb",
        [
            md(
                """# BSR算法与单组真实实验
先在00准备core环境，再选择本Notebook的BSR TensorFlow 2.5内核。
下面保留固定上游代码的分块、置换和旋转函数，便于逐行审阅；正式攻击仍调用同一项目中的已验证入口，避免复制后悄悄改变算法。
来源：https://github.com/Trustworthy-AI-Group/BSR ，固定提交见`SOURCE_COMMIT.txt`。"""
            ),
            code(COMMON),
            code(
                """# TF1图模式和TensorFlow Addons旋转，与原复现一致。
import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import tensorflow_addons as tfa
from types import SimpleNamespace
FLAGS = SimpleNamespace(num_block=2, num_copies=20, max_angles=0.2)
# 原函数沿两个轴随机分块/置换；分块旋转为std=0.2弧度的截断正态。
"""
            ),
            code(functions),
            md(
                """## 攻击优化
对每张输入优化扰动，不训练分类器或生成网络。每次迭代对20份BSR变换计算交叉熵梯度，按图像平均绝对梯度归一化，累积动量，沿符号方向更新并投影到ε约束内。
正式参数：ε=16/255，10次迭代，步长1.6/255，动量1，2×2分块，20份变换，seed=0；batch=5，gradient_chunk=8。
默认源标签来自源模型干净预测；零梯度贡献0且保留动量，NaN/Inf仍报错。保存PNG后再次检查L∞≤16。"""
            ),
            code(
                """# 展示实际执行的优化实现。源代码与Notebook均随容器分发。
from IPython.display import Code, display
display(Code(filename=str(ROOT/"scripts/attack_table12.py"), language="python"))"""
            ),
            code(
                """# 权重与数据按需下载；已有资源请按README只读挂载到/inputs/assets。
DOWNLOAD_PAPER_RESOURCES = False
if DOWNLOAD_PAPER_RESOURCES:
    run(["bash", APP/"container/resources.sh", "paper"])
else:
    print("未下载数据/模型。")"""
            ),
            code(
                """# 真实5张输入的小规模检查；参数保留10步/20份变换，但不是1000张论文结果。
RUN_SMOKE = False
SOURCE = "inception_v3"
MODELS = ["inception_v3", "inception_v4", "inception_resnet_v2", "resnet_v2"]
if RUN_SMOKE:
    import time
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("未检测到GPU；请用 --gpus all 启动容器。")
    tf_run("assets.py", "--subset", "5", "--smoke-dir", "assets/notebook_smoke")
    OUTPUT = ROOT/"runs"/("notebook_smoke_"+time.strftime("%Y%m%dT%H%M%S"))
    tf_run("attack_table12.py", "--method", "BSR", "--source", SOURCE,
           "--data", ROOT/"assets/notebook_smoke", "--output", OUTPUT,
           "--batch", "5", "--copies", "20", "--iterations", "10",
           "--gradient-chunk", "8", "--seed", "0", "--zero-gradient-policy", "zero")
    tf_run("evaluate_all.py", "--run", OUTPUT, "--data", ROOT/"assets/notebook_smoke", "--models", *MODELS)
    print("真实小样本结果:", OUTPUT)
else:
    print("未执行攻击；没有预填ASR结果。")"""
            ),
            code(
                """# 仅在上一格真正产生结果后读取；不把示意值当作实验结果。
if RUN_SMOKE:
    for file in sorted((OUTPUT/"metrics").glob("*.json")):
        print(file.name, json.loads(file.read_text()))"""
            ),
        ],
        kernel="bsr-tf25",
    )
    save(
        "02_论文表格与防御复现_中文详注版.ipynb",
        [
            md(
                """# 论文表格与防御复现
Table1涵盖四源模型与原有七个评测模型。原PAM实现/3路径语义预测器权重仍缺失，不伪造PAM行。
表2/3/4/5/6/7采用已授权的组合名称顺序及明确披露的补充设置，不标称全部已获得作者确认。
默认只显示计划；完整实验需要core、数据/权重，以及表4的defense环境和防御权重。"""
            ),
            code(COMMON),
            code(
                """# 无GPU、无权重也能列出计划和阻塞项。
run([sys.executable, ROOT/"scripts/run_table12.py", "--table", "1"])
run([sys.executable, ROOT/"scripts/run_remaining.py", "--table", "all", "--phase", "full"])"""
            ),
            code(
                """# 防御环境与作者权重分别准备，不把“装了库”等同于“权重齐全”。
PREPARE_DEFENSE_ENV = False
DOWNLOAD_DEFENSE_WEIGHTS = False
if PREPARE_DEFENSE_ENV:
    run(["bash", APP/"container/bootstrap.sh", "defense"])
if DOWNLOAD_DEFENSE_WEIGHTS:
    run(["bash", APP/"container/resources.sh", "defenses"])"""
            ),
            code(
                """# Table1正式1000张；跳过明确缺失的PAM，不替换为其他方法。
RUN_TABLE1 = False
if RUN_TABLE1:
    tf_run("run_table12.py", "--table", "1", "--only-available", "--execute")"""
            ),
            code(
                """# 依次表2、5、6、7、3、4。OOM可记录后继续；普通错误仍停止。
RUN_REMAINING = False
if RUN_REMAINING:
    run(["conda", "run", "--no-capture-output", "-n", "bsr-tf25", "bash",
         ROOT/"scripts/run_remaining_in_order.sh", "full", "--continue-on-oom"])
else:
    print("未启动正式剩余表格实验。")"""
            ),
            md(
                """结果位于`runs/remaining_full_v3/`。`COMPLETE_表号`与`FINISHED_WITH_GAPS_表号`含义不同；查看`status_*.json`、`skipped_*.json`。
部分防御缺失时不计算冒充完整8防御的平均值。分类器原始逐图预测、ASR_all、干净正确子集ASR、扰动检查均保留。"""
            ),
        ],
    )
    save(
        "03_三组配对背景实验_中文详注版.ipynb",
        [
            md(
                """# 三组配对背景实验：每组100张，每象限25张
实验1：白背景、主体位于四象限中心；实验2：在实验1成图重新检测/分割，裁切并居中放大；实验3：主体像素/位置/大小与实验1完全一致，仅换相关背景。
25类×每类4个新生成实例，每类每象限1张。实验2主动改变几何尺度，不能声称三组几何完全一样。
SDXL-Turbo生成；Grounding DINO定位；SAM2.1分割。检测失败或不合格图片需重做，不能按ASR筛样本。"""
            ),
            code(COMMON),
            code(
                """# 选择样本量：默认每组100张；设为1000时恢复旧规模。
N_SUBJECTS = 100
sys.path.insert(0, str(ROOT/"scripts"))
from paired_geometry import load_protocol
config = load_protocol(N_SUBJECTS)
assert len(config["classes"])*config["subjects_per_class"] == N_SUBJECTS
assert config["subjects_per_class"] % 4 == 0
print(json.dumps({k: config[k] for k in ["n", "per_quadrant", "source_models", "target_models", "attack"]}, indent=2))
print(f"BSR四源×四目标：12组攻击、{12*N_SUBJECTS}张对抗图、48项ASR。")"""
            ),
            code(
                """PREPARE_PAIRED_ENV = False
DOWNLOAD_GENERATION_AND_SEGMENTATION_MODELS = False
if PREPARE_PAIRED_ENV:
    run(["bash", APP/"container/bootstrap.sh", "paired"])
if DOWNLOAD_GENERATION_AND_SEGMENTATION_MODELS:
    run(["bash", APP/"container/resources.sh", "paired"])"""
            ),
            code(
                """# 生成、分割、配对、居中与联系表；仍不自动声明语义审核通过。
GENERATE_PAIRED = False
if GENERATE_PAIRED:
    run(["bash", ROOT/"scripts/run_prepare_paired.sh", str(N_SUBJECTS)])
else:
    print("未生成图像。已有图像不会被当作此次已生成的数据。")"""
            ),
            md(
                """下载`assets/paired_bsr_100/review/`查看5张联系表（1000张模式为50张），逐一确认类别、单主体、分割、背景语义及居中效果。
实验1/3最长边42%；实验2最长边88%，不等于主体像素面积88%。不同背景的低干净准确率不能误解为攻击更强。
只有实际人工审阅后，才运行下一格声明确认。"""
            ),
            code(
                """APPROVE_AFTER_REVIEW = False
REVIEWER = ""
if APPROVE_AFTER_REVIEW:
    if not REVIEWER: raise ValueError("请记录实际审核者。")
    run(["conda", "run", "--no-capture-output", "-n", "bsr-subjects", "python",
         ROOT/"scripts/paired_subject_assets.py", "approve", "--count", str(N_SUBJECTS), "--reviewer", REVIEWER,
         "--confirm-all-reviewed"])"""
            ),
            code(
                """RUN_PAIRED_BSR = False
if RUN_PAIRED_BSR:
    tf_run("run_paired_bsr.py", "--count", str(N_SUBJECTS), "--execute")
else:
    print("未运行12组正式BSR；ASR留空，不能填示意数值。")"""
            ),
            md(
                """结果包括48项summary、4×4矩阵、逐图预测、三组共同干净正确子集ASR与配对差值。
主体像素一致性由代码断言；语义相关性与视觉质量仍需人工审核。模型版本、提示词、seed、图像hash和分割记录都保存。"""
            ),
        ],
    )
    save(
        "04_验收与完整导出_中文详注版.ipynb",
        [
            md(
                """# 验收与导出
查看真实完成标志、逐图数量和缺口，再导出。导出包含数据、生成样本、运行结果、配置和代码，排除预训练权重及环境缓存。
这不会删除服务器原结果，也不会重复生成完整包与分块包。"""
            ),
            code(COMMON),
            code(
                """for folder in [ROOT/"runs/remaining_full_v3", ROOT/"runs/paired_bsr_100", ROOT/"runs/paired_bsr_1000"]:
    print("\\n结果目录:", folder)
    if not folder.exists():
        print("尚无结果")
        continue
    for path in sorted(folder.glob("status_*.json")):
        print(path.name, json.loads(path.read_text()))
    print("完成标志:", [p.name for p in folder.glob("COMPLETE*")])
    print("有缺口标志:", [p.name for p in folder.glob("FINISHED_WITH_GAPS*")])"""
            ),
            code(
                """# 确认已有结果和足够空间后再导出；默认不自动写大归档。
EXPORT_RESULTS = False
if EXPORT_RESULTS:
    run([sys.executable, APP/"container/export_results.py"])
else:
    print("未导出。空间不足可用CLI export_results.py --stdout 经SSH流式下载。")"""
            ),
            md(
                """下载workspace的`exports/`中的tar.gz及SHA256SUMS。先验证hash，再解压。
挂载命名卷bsr-workspace时，Notebook、环境下载缓存和全部结果在容器退出后仍保留；不要在验证下载完整前删除该卷。"""
            ),
        ],
    )


if __name__ == "__main__":
    main()
    from annotate_code import annotate_notebooks

    annotate_notebooks()
