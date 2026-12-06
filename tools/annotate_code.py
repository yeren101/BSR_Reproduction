"""Add Chinese reading notes without changing executable Python statements.

Run after build_notebooks.py or after synchronizing the isolated source snapshot.
The release checks compare ASTs and upstream hashes independently.
"""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = "# 中文阅读说明"
DESCRIPTIONS = {
    "adaptive_geometry.py": (
        "自适应分块的几何运算",
        "输入热图、特征和可选部位框，输出切割坐标与可微分图像变换。",
        "这是新增方法的实现，不属于作者原始随机BSR。",
    ),
    "assets.py": (
        "数据核验及小样本准备",
        "读取原始清单、检查文件哈希，并按明确数量建立smoke数据。",
        "smoke用于检查能否运行，不能代替正式千图结果。",
    ),
    "attack_extended.py": (
        "组合方法和四模型集成攻击",
        "读取方法名称、源模型和数据，输出对抗PNG、配置与代码快照。",
        "顺序按名称执行；TI在反向传播中卷积梯度，paper_exact=False。",
    ),
    "attack_table12.py": (
        "单源攻击的核心图计算",
        "加载固定的作者变换函数和分类器，逐批优化输入扰动并保存PNG。",
        "不训练模型权重；BSR使用20份变换、10轮优化，默认源预测标签。",
    ),
    "audit_results.py": (
        "逐图复算与论文对照",
        "读取运行目录、预测CSV和指标JSON，按样本身份与配置匹配论文单元格。",
        "完整千图、缩短诊断、PAM缺失和未测结果必须分别记录。",
    ),
    "build_attention_cache.py": (
        "新增裁切方法的注意力缓存",
        "使用指定源模型的干净图建立热图和特征缓存。",
        "缓存需与模型及数据目录相匹配，不能借用目标模型信息。",
    ),
    "check_checkpoints.py": (
        "TF检查点结构核验",
        "检查模型文件与变量命名是否符合加载约定。",
        "文件可读不等于干净准确率或攻击ASR已经验证。",
    ),
    "clean_baseline.py": (
        "干净图像基线评测",
        "加载指定分类器，对干净图像记录预测、正确数和准确率。",
        "后续条件ASR需要参考干净预测，避免把原本错分计作攻击新效果。",
    ),
    "clean_defenses.py": (
        "防御方法的干净基线",
        "在未加攻击扰动的输入上评测防御和分类器。",
        "随机防御可能弃权，需保留原始记录并明确分母。",
    ),
    "defense_tf.py": (
        "TensorFlow防御预处理",
        "封装FD、JPEG、位深等处理，并输出交给分类器的图像。",
        "预处理后的像素差不是原始攻击扰动；扰动约束要在防御前检查。",
    ),
    "defense_torch.py": (
        "PyTorch学习式防御",
        "加载HGD或随机平滑等模型，返回干净与对抗输入的预测。",
        "独立环境避免升级TF旧依赖，RS弃权不能悄悄忽略。",
    ),
    "download_assets.py": (
        "论文数据和分类器下载",
        "按资源清单下载文件并校验哈希。",
        "下载中间文件不能当成完整权重；不会启动攻击。",
    ),
    "download_paired_models_local.py": (
        "在本地准备生成与分割模型",
        "读取固定版本的模型资源，分段下载以供传往服务器。",
        "与实际攻击的四个TF分类器权重分开管理。",
    ),
    "download_paired_pip_local.py": (
        "本地准备配对环境的Linux依赖",
        "解析并下载目标Python/Linux平台对应的wheel。",
        "不能把Windows安装目录直接复制到Linux当成可用环境。",
    ),
    "download_segmented.py": (
        "分段资源下载",
        "按字节范围获取大文件并核对最终完整性。",
        "重试和续传只处理网络故障，不能跳过校验。",
    ),
    "evaluate.py": (
        "单个目标分类器的真实评测",
        "读取保存的对抗PNG及其干净配对图，输出逐图CSV和统计JSON。",
        "ASR_all用全部图像作分母，ASR_clean_correct只用干净分类正确子集。",
    ),
    "evaluate_all.py": (
        "目标模型评测调度",
        "逐个启动evaluate.py，减少同时加载多模型造成的显存占用。",
        "目标模型列表决定矩阵列数，不代表这些模型都参与攻击生成。",
    ),
    "evaluate_cat_crops.py": (
        "猫主体裁切诊断",
        "比较指定开发样本上的主体框与分块位置。",
        "该开发诊断不属于100张新生成配对实验的正式ASR。",
    ),
    "evaluate_cut_pilot.py": (
        "分块策略的小规模先导评测",
        "读取少量输入并比较不同切割策略。",
        "先导结果用于调试，不能替代固定评测集结论。",
    ),
    "export.py": (
        "项目结果归档",
        "流式打包实验数据、样本和结果，支持校验及分块输出。",
        "权重和环境缓存按规则排除，导出前应确认结果不再变化。",
    ),
    "fetch_defense_assets.py": (
        "防御权重下载",
        "从已记录的作者来源取得HGD、NRP等权重。",
        "只下载资源，防御评测需要相应环境和分类器。",
    ),
    "fetch_rs_checkpoint.py": (
        "随机平滑模型权重提取",
        "从远程归档读取需要的RS检查点。",
        "避免把整个大归档复制多份，仍需检查目标文件是否完整。",
    ),
    "finalize_offline_server.py": (
        "离线部署清单定稿",
        "汇总已下载环境包、资源与校验信息。",
        "清单只说明交付范围，不代表服务器已完成GPU实验。",
    ),
    "finalize_paired_incremental.py": (
        "配对实验增量打包",
        "区分旧缓存可复用内容和新增代码、环境包及模型。",
        "减少重复上传，安装目标与原运行目录保持隔离。",
    ),
    "install_paired_incremental.py": (
        "配对环境隔离安装",
        "审计旧资源并安装到新前缀，尽量复用现有离线包。",
        "不覆盖正在运行的旧项目或其Python环境。",
    ),
    "integrate_assets.py": (
        "资源解包与目录整合",
        "将已校验的数据和模型整理到约定目录。",
        "先验证源文件，再复制或链接，避免混入半下载文件。",
    ),
    "package_deployment.py": (
        "部署包生成",
        "按代码、数据和防御资源的边界建立ZIP与校验清单。",
        "输出可传输部署材料，不执行远程服务器命令。",
    ),
    "paired_geometry.py": (
        "配对实验的像素与位置控制",
        "生成平衡计划、放置主体并与背景合成；load_protocol选择样本量。",
        "实验1与3复用同一主体RGB和掩码，实验2有意改变主体几何。",
    ),
    "paired_subject_assets.py": (
        "生成、识别、分割和三组配对数据",
        "按stage分别运行SDXL、GroundingDINO和SAM2，保存图像、检测记录和审核清单。",
        "每组100张需--count 100；类别和背景语义仍需人工审阅。",
    ),
    "prepare_code.py": (
        "固定作者代码的兼容准备",
        "从上游快照生成适配TF2.5兼容图模式的运行文件。",
        "修改来源、命名和兼容层均应留痕，不悄悄替换论文算法。",
    ),
    "prepare_defenses.py": (
        "第三方防御代码的兼容整理",
        "准备防御入口、依赖适配及运行目录。",
        "代码已准备不等于权重齐备或防御ASR已完成。",
    ),
    "prepare_nips_weights.py": (
        "NIPS防御权重命名准备",
        "处理预训练检查点，使变量作用域与实际防御网络对应。",
        "原始权重来源及变换后的变量对应需可核查。",
    ),
    "prepare_offline_server.py": (
        "服务器离线材料准备",
        "下载并整理目标Linux的Conda包和防御依赖。",
        "仅准备部署材料，不代表创建了可运行GPU环境。",
    ),
    "prepare_offline_tf25.py": (
        "TF2.5离线环境包准备",
        "固定Python、CUDA、cuDNN与pip依赖并核验下载完整性。",
        "旧TF环境版本严格约束，不直接安装最新依赖覆盖。",
    ),
    "prepare_paired_models.py": (
        "配对实验模型下载入口",
        "下载固定revision的SDXL、GroundingDINO和SAM2权重及SAM源码。",
        "HF_ENDPOINT可覆盖镜像地址；校验完整权重后才能生成图像。",
    ),
    "recover_export.py": (
        "校验并恢复完整或分块归档",
        "按清单合并读取分块，检查成员哈希并恢复数据。",
        "不能把缺块、半包或路径越界的成员当成可恢复结果。",
    ),
    "remaining_failures.py": (
        "实验子进程错误分类",
        "记录命令日志，把明确GPU OOM与其他执行错误区分开。",
        "继续OOM只跳过该项，其他错误仍需停止并定位。",
    ),
    "render_adaptive_samples.py": (
        "裁切与旋转的可视化",
        "读取切割记录和原图，输出便于检查的分块示意。",
        "示意图不等于捕获了攻击迭代中每个真实梯度输入。",
    ),
    "resume_core_suite.py": (
        "基础实验断点续跑",
        "结合完成标记、图像数量和指标校验复用已有完整运行。",
        "不得仅凭目录存在就判定成功，也不得与其他GPU任务冲突。",
    ),
    "retry_failed_numeric.py": (
        "数值失败的定向重试",
        "读取失败诊断，只重跑指定问题配置。",
        "保留失败现场，NaN或越界图像不能直接保存并计入ASR。",
    ),
    "run_defense.py": (
        "单项防御评测总入口",
        "先建立干净与对抗配对输入，再调用对应TF或Torch实现并汇总。",
        "报告弃权及条件ASR，不把只有部分防御的结果算作完整八防御平均。",
    ),
    "run_paired_bsr.py": (
        "三组配对实验的攻击和统计",
        "验证人工审核清单，运行12组BSR，输出48项ASR及配对差值。",
        "--count 100对应独立目录；对角线12项白盒，另36项是迁移评测。",
    ),
    "run_remaining.py": (
        "论文剩余表格的调度与恢复",
        "默认只打印计划；--execute才执行，按协议哈希管理状态和结果。",
        "PAM保留缺失，OOM与完整成功区分记录，组合采用用户授权补充协议。",
    ),
    "run_table12.py": (
        "论文表1/2的任务入口",
        "生成源模型与攻击方法的任务组合，并按需启动执行。",
        "先看计划与缺失项，再决定实际运行。",
    ),
    "samples.py": (
        "原始BSR算子样本导出",
        "保存原图、随机分块、旋转块和拼接图以及对应元数据。",
        "用于解释算子，不能当作最终对抗PNG或ASR结果。",
    ),
    "summarize.py": (
        "已有指标的轻量汇总",
        "读取已落盘metrics文件并导出便于比较的表。",
        "没有原始记录的格子应缺失，不填示意数字。",
    ),
    "verify_export.py": (
        "结果导出包核验",
        "检查归档成员、体积及哈希是否与清单一致。",
        "下载后先核验，再决定是否清理服务器原数据。",
    ),
    "verify_formal_pixels.py": (
        "正式对抗PNG的像素核验",
        "按同名原图逐像素检查uint8域L∞扰动。",
        "此核验独立于ASR，不因模型错分就放宽ε约束。",
    ),
    "verify.py": (
        "容器静态与可选算子核验",
        "默认检查Notebook、Python语法和JSON；显式--cpu/--gpu才运行TF。",
        "静态PASS不表示GPU可用、环境安装完成或论文ASR复现成功。",
    ),
    "export_results.py": (
        "容器持久化数据完整导出",
        "归档运行、生成数据、Notebook和代码，输出逐文件清单与压缩包哈希。",
        "包含100张配对数据；排除预训练权重与环境缓存，支持stdout流式下载。",
    ),
    "operator_check.py": (
        "无分类器权重的真实BSR检查",
        "调用作者变换，检查张量形状和反向梯度的有限性。",
        "只用2副本降低诊断成本，不计算ASR，不等同正式20副本实验。",
    ),
    "build_notebooks.py": (
        "Notebook源码生成器",
        "将阅读说明、参数开关和真实脚本调用写成5份Notebook。",
        "默认所有下载、安装与GPU运行开关关闭，避免打开文件就触发实验。",
    ),
    "build_portable_image.py": (
        "可加载Docker归档构建",
        "核对基础镜像digest和每层diff_id，添加应用层并写出Docker manifest。",
        "未执行的RUN不会假称已完成，深度学习环境仍在容器运行时准备。",
    ),
}

FUNCTIONS = {
    "author_functions": "从固定上游源码抽取函数定义，避免重新手写BSR造成算法漂移。",
    "logits": "复用分类器变量做前向推理，网络is_training=False，权重不会更新。",
    "body": "一次扰动迭代：构造变换副本、求梯度、归一化、累积动量并投影。",
    "chunk_body": "只分批做分类器前后向，损失按总副本数归一化，再回传同一变换图。",
    "fail_numeric": "保存出错批次和中间值，帮助定位NaN或PNG扰动越界，随后由调用处报错。",
    "recipe": "把名称拆成阶段；TIM/SIM/DIM映射成TI/SI/DI，Admix附带尺度变换。",
    "ti_marker": "前向保持像素不变，反向对输入梯度做7×7高斯卷积。",
    "transformed": "严格按已记录的stages顺序构造副本，同时累计标签重复次数。",
    "iteration": "执行一轮扩展攻击，最后只更新输入扰动，不更新分类器参数。",
    "model_gradient": "逐个模型累加交叉熵梯度，实现等权损失集成并降低峰值显存。",
    "load_protocol": "只调整样本总数、每象限数和每类实例数，保留攻击与模型配置。",
    "make_plan": "按类别和象限建立固定ID与种子，拒绝总数或象限分布不平衡的配置。",
    "place": "裁出透明主体，等比例缩放后放置在指定中心；同时返回RGB、二值掩码和框。",
    "compose": "只替换掩码外背景，掩码内主体RGB逐像素复用。",
    "save_checked": "给每张图保存来源和哈希；配方不一致时保留历史，避免静默覆盖。",
    "Segmenter": "GroundingDINO负责文字类别定位，SAM2负责根据检测框分割主体。",
    "mask": "检测后NMS须剩一个主体，再选SAM质量最高的掩码，并检查面积与边缘。",
    "summarize": "按图像ID对齐三组预测，分别统计全样本、共同干净正确子集和配对差值。",
    "audit_pair": "从逐图预测重新计数分子与分母，并与记录的汇总指标交叉核对。",
    "build_report": "只有匹配样本、完成标记及配置的结果才进入论文对照表。",
    "download_with_retry": "复用断点缓存并按有限次数重试，网络失败不会变成成功状态。",
    "verify_weights": "核对模型文件完整性；存在同名文件不代表下载完整。",
    "complete_attack": "同时检查完成标记、图像数量与指标，避免复用半完成任务。",
    "ensure_attack": "符合当前协议的完整结果可复用，否则创建新运行并记录状态。",
    "gap": "把缺失方法及原因写入skipped文件，保持部分完成的状态可见。",
    "is_gpu_oom": "识别明确GPU显存耗尽；不能把任意异常都归为可忽略OOM。",
    "run_command": "保存子进程日志并检查退出状态，让错误向上层调度器传播。",
    "sha": "逐块计算SHA256，避免为校验而把整个大文件一次读入内存。",
    "fingerprint": "对排序后的配置JSON取哈希，用于识别不同实验协议。",
    "recover": "先校验归档结构与成员，再恢复结果，防止缺块或错误路径混入。",
}

# Exact anchors only add explanatory lines; no replacement of calculations.
ANCHORS = {
    "attack_table12.py": [
        (
            " x0=tf.placeholder",
            "输入张量为[B,299,299,3]且归一化到[-1,1]；32/255对应uint8域的16像素预算。",
        ),
        (
            "  donor=funcs['admix']",
            "Admix从当前批次构造供体；后面的梯度聚合遵循原实现，不新增供体反向路径。",
        ),
        ("  repeated=", "副本数决定标签平铺次数。BSR、Admix和SI叠加时会显著放大中间张量。"),
        (
            "  if a.gradient_chunk:",
            "gradient_chunk控制一次送入分类器的副本数，不能直接减少正式变换副本总数。",
        ),
        (
            "  g=tf.check_numerics",
            "先拒绝NaN/Inf，再处理梯度范数为0的情况；不能把非有限值直接转成PNG。",
        ),
        (
            "  m=momentum+g",
            "动量系数固定为1。正负符号确定更新方向，lo/hi把结果限制在原图扰动范围内。",
        ),
        (
            "   saved=np.rint",
            "[-1,1]还原到[0,255]，先四舍五入再转uint8，防止截断引入额外像素偏差。",
        ),
        ("   linf=float", "保存前在真实PNG像素域检查L∞≤16；超限即保存诊断并停止。"),
    ],
    "attack_extended.py": [
        (
            "    x0=tf.placeholder",
            "集成标签取四模型干净logits均值的argmax；单源模式只使用该源预测。",
        ),
        ("    def transformed", "BSR-SI-TI-DIM按名称顺序组织，TI只改变反向梯度。"),
        ("    eps=32./255", "模型输入是[-1,1]，所以像素域16/255的预算在这里乘2。"),
        ("    config=dict", "所有补充组合约定进入config，paper_exact=False不能改成严格作者配置。"),
    ],
    "evaluate.py": [
        (
            "SPECS={",
            "每项依次给出网络、arg_scope、变量作用域、检查点文件与预测端点。0类是背景，真实标签为1–1000。",
        ),
        ("   cp=sess.run", "相同模型分别预测干净图和已保存的对抗PNG，确保结果包含保存量化的影响。"),
        (" correct=[", "条件ASR只保留该目标模型原本分类正确的图；分母为0时记录None而非伪造0%。"),
    ],
    "paired_subject_assets.py": [
        (
            "    if a.stage=='generate':",
            "每个主体和背景分别生成。prompt只能提出约束，最终语义质量还需人工审核。",
        ),
        (
            "    if a.stage in ['extract','recenter']:",
            "分割与生成分进程运行，避免SDXL和分割网络同时占满GPU。",
        ),
        (
            "                    truth=np.asarray",
            "实验2用已知合成掩码核对重新检测结果，IoU不足0.9则拒绝该样本。",
        ),
        (
            "    if a.stage=='compose':",
            "实验1白底与实验3相关背景共享同一前景RGB和位置，保证只比较背景变化。",
        ),
        (
            "    if a.stage=='review':",
            "每页包含20个主体的三组图，100张模式共5页；此阶段只生成审核材料。",
        ),
        (
            "    if a.stage=='approve':",
            "只有用户实际检查全部图像后才运行approve，审核文件冻结之后用于攻击的数据哈希。",
        ),
    ],
    "run_paired_bsr.py": [
        (
            "            clean=np.array",
            "共同干净正确集合取三组交集，排除不同背景造成的基线准确率差异。",
        ),
        (
            "            for i in [1,2]:",
            "配对差值分别为实验2减实验1、实验3减实验1，单位换成百分点。",
        ),
        (
            "    if not a.execute:return",
            "默认只打印计划。必须显式--execute，并通过审核和进程互斥检查后才启动GPU。",
        ),
        (
            "    approval=json.loads",
            "核对审核时冻结的图像哈希，防止审核后换图或把1000张目录误用为100张。",
        ),
        (
            "    for exp in EXPERIMENTS:",
            "外层条件×四源模型共12次攻击，每次在四目标上评测，共48项。",
        ),
    ],
    "run_remaining.py": [
        (
            "    statefile=out/'state.json'",
            "协议哈希包含代码内容；即便只加注释也会变更哈希，旧未完成任务宜继续用原版本。",
        ),
        (
            "        except GpuOutOfMemory",
            "只有明确OOM且开启continue-on-oom才跳过，缺口会写入状态而不是填充结果。",
        ),
        (
            "    full_marker=out/",
            "完成全部可用任务与带缺口结束使用不同标记，PAM缺失还需看known_unavailable。",
        ),
    ],
    "prepare_paired_models.py": [
        (
            "def main():",
            "下载源可由HF_ENDPOINT或命令行覆盖；模型revision保持固定，禁止把半文件当作已完成权重。",
        ),
    ],
    "export_results.py": [
        (
            "    roots=[",
            "明确列出可导出范围，包含原图、100/500/1000张生成数据、运行结果与Notebook。",
        ),
        (
            "            lower=path.name.lower()",
            "权重与模型参数排除于结果包；它们可按固定来源重新下载。",
        ),
        (
            "            after=path.stat()",
            "导出过程中大小或修改时间变化即报错，避免得到运行中不断变化的快照。",
        ),
    ],
}


def add_comments(path):
    source = path.read_text(encoding="utf8")
    if MARKER in source:
        return
    before = ast.dump(ast.parse(source), include_attributes=False)
    for anchor, explanation in ANCHORS.get(path.name, []):
        start = source.find(anchor)
        if start < 0:
            continue
        line = source.rfind("\n", 0, start) + 1
        indent = source[line : line + len(source[line:]) - len(source[line:].lstrip(" "))]
        source = source[:line] + indent + "# " + explanation + "\n" + source[line:]
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    inserts = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in FUNCTIONS:
            indent = " " * node.col_offset
            inserts.append((node.lineno - 1, indent + "# " + FUNCTIONS[node.name] + "\n"))
    for index, line in sorted(inserts, reverse=True):
        lines.insert(index, line)
    title, io, caution = DESCRIPTIONS[path.name]
    header = (
        MARKER
        + "："
        + title
        + "\n# 输入/输出："
        + io
        + "\n# 核对重点："
        + caution
        + "\n# 总体阅读顺序见项目根目录《代码阅读指南.txt》。\n\n"
    )
    result = header + "".join(lines)
    if ast.dump(ast.parse(result), include_attributes=False) != before:
        raise RuntimeError("Annotation changed executable AST: " + str(path))
    path.write_text(result, encoding="utf8", newline="\n")


CELL_COMMENTS = {
    "def run(args):": "# 将命令作为参数列表调用，出错立即停止；不拼接未经检查的shell字符串。",
    "def tf_run(script, *args):": "# Jupyter控制内核与TF旧依赖隔离，攻击始终交给bsr-tf25子进程。",
    "ROOT = Path(": "# ROOT保存只读风格的代码入口，assets/runs等目录由容器链接到持久化卷。",
    "def get_length(length):": "# 作者函数：随机产生每轴块长度，并补偿取整误差，保证拼接尺寸不变。",
    "def shuffle(x):": "# BS消融：只在两个轴上做分块置换，不做旋转。",
    "def shuffle_rotate( x):": "# BSR基础变换：分块、置换后对每块独立旋转，保持输出总宽高。",
    "def BSR(x):": "# 沿batch轴拼接num_copies份变换；这不是重复训练20个模型。",
    "    width_length, height_length =": "# 注意：这里的NumPy随机数在TF图构建时取样，和运行时TF角度采样的时机不同。",
    "    rands = tf.truncated_normal": "# 原作者保留的随机张量；不要自行把max_angles改解释为均匀±24度。",
    "N_SUBJECTS = 100": "# 改样本量只影响配对数据规模，不改变BSR的ε、步数、变换副本和模型权重。",
    '    tf_run("attack_table12.py"': "# 生成阶段只加载源模型；evaluate_all随后加载目标模型，读取已保存PNG计算ASR。",
    "APPROVE_AFTER_REVIEW = False": "# 只有人工检查过联系表，才能将此开关设True；不能按攻击ASR挑选图像。",
    "RUN_PAIRED_BSR = False": "# 开启后会真实占用GPU；False只保留计划，不会生成任何ASR数字。",
    "EXPORT_RESULTS = False": "# 输出仅有一个tar.gz及校验文件；原始结果不会被删除。",
}

GUIDES = {
    "00": "## 阅读与运行边界\n先看本页静态检查，再准备环境。模型下载和实验都有单独的False开关。\n`verify`只检查材料是否可解析；`--cpu/--gpu`才执行真实BSR算子。算子通过仍不表示分类器ASR已经复现。\n现有模型可只读挂载复用，不必再次下载。",
    "01": "## 如何读这一页\n1. 作者函数区说明随机分块、置换、旋转和副本拼接。\n2. 攻击入口区展示实际使用的`attack_table12.py`，重点看输入归一化、分块梯度、动量和投影。\n3. 运行区先保存对抗PNG，再重新加载并评测，避免把中间变换图当成对抗输出。\n作者函数中的NumPy分块/置换在TF图构建时固定，TF角度操作在运行时采样，二者不可混为一谈。",
    "02": "## 表格、方法与状态的对应关系\n表1比较单个源模型生成的迁移攻击。表2、5、6、7改变组合或源模型。表3是四模型集成生成。表4才是8种防御。\n`--execute`前只看计划；PAM缺失不替换为自造算法。组合代码中的`paper_exact=False`记录补充协议，不应删掉。\n已完成、OOM缺口及仍未运行的防御需分别报告，不能把失败格填0或计算不完整的行平均。",
    "03": "## 当前采用100张模式\n每组100张、四象限各25张，25类每类4个主体，每类每个象限1张。三组共300张干净图像。\n12组攻击输出1200张对抗图像；4×4×3=48项ASR，其中12项白盒、36项迁移。\n实验1/3共享前景像素、尺寸和位置；实验2通过检测分割后居中放大。分割质量由IoU和人工审核共同控制。\n模型参数不随样本数改变。100张时错分1张对应1个百分点，更适合流程和初步假设检查。",
    "04": "## 保存与下载的范围\n命名卷中的`runs`、`samples`、生成图像、审核清单、Notebook、配置和代码都可导出。\n预训练权重和Python环境缓存不放进结果包。`MANIFEST.json`逐文件核验，`.sha256`验证整个压缩包。\n服务器空间不足时用`--stdout`流式传输，不再同时保留完整归档和拆分副本。下载核验前保留原始数据。",
}


def annotate_notebooks():
    count = 0
    for path in (ROOT / "notebooks").glob("*.ipynb"):
        nb = json.loads(path.read_text(encoding="utf8"))
        if any(c.get("metadata", {}).get("bsr_reading_guide") for c in nb["cells"]):
            continue
        guide = dict(
            cell_type="markdown", metadata={"bsr_reading_guide": True}, source=GUIDES[path.name[:2]]
        )
        nb["cells"].insert(1, guide)
        for c in nb["cells"]:
            if c["cell_type"] != "code":
                continue
            source = c["source"]
            if isinstance(source, list):
                source = "".join(source)
            before = ast.dump(ast.parse(source), include_attributes=False)
            lines = []
            for line in source.splitlines():
                for anchor, explain in CELL_COMMENTS.items():
                    if line.startswith(anchor):
                        lines.append(" " * (len(line) - len(line.lstrip())) + explain)
                lines.append(line)
            result = "\n".join(lines)
            if ast.dump(ast.parse(result), include_attributes=False) != before:
                raise RuntimeError("Notebook annotation changed code")
            c["source"] = result
            c["execution_count"] = None
            c["outputs"] = []
        for i, c in enumerate(nb["cells"]):
            c["id"] = "cell-%03d" % i
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf8", newline="\n")
        count += 1
    return count


def main():
    changed = []
    for folder in ["project/scripts", "container", "tools"]:
        for path in (ROOT / folder).glob("*.py"):
            if path.name == "annotate_code.py":
                continue
            if path.name not in DESCRIPTIONS:
                raise RuntimeError("Missing file-specific explanation: " + str(path))
            add_comments(path)
            changed.append(str(path.relative_to(ROOT)))
    annotate_notebooks()
    print("Annotated", len(changed), "Python entry/helper files and five notebooks")


if __name__ == "__main__":
    main()
