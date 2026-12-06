# 中文阅读说明：无分类器权重的真实BSR检查
# 输入/输出：调用作者变换，检查张量形状和反向梯度的有限性。
# 核对重点：只用2副本降低诊断成本，不计算ASR，不等同正式20副本实验。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Actual author BSR transforms/gradient sanity, without classifier weights or ASR."""
import json, os, sys
from pathlib import Path

ROOT = Path(os.environ.get("BSR_PROJECT", "/opt/bsr/project"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
from types import SimpleNamespace
from attack_table12 import author_functions

gpu = "--gpu" in sys.argv
devices = tf.config.list_physical_devices("GPU")
if gpu and not devices:
    raise SystemExit("No GPU visible; use docker --gpus all and NVIDIA Container Toolkit")
tf.set_random_seed(0)
np.random.seed(0)
flags = SimpleNamespace(num_block=2, num_copies=2, max_angles=0.2)
fn = author_functions(flags)
x = tf.placeholder(tf.float32, [2, 299, 299, 3])
transformed = fn["BSR"](x)
gradient = tf.gradients(tf.reduce_sum(transformed), x)[0]
config = tf.ConfigProto()
config.gpu_options.allow_growth = True
if not gpu:
    config.device_count["GPU"] = 0
with tf.Session(config=config) as session:
    image = np.random.RandomState(0).uniform(-1, 1, (2, 299, 299, 3)).astype("float32")
    value, grad = session.run([transformed, gradient], {x: image})
assert value.shape == (4, 299, 299, 3)
assert np.isfinite(value).all() and np.isfinite(grad).all()
report = dict(
    test="author_BSR_operator_only",
    classifier_loaded=False,
    ASR_computed=False,
    mode="gpu" if gpu else "cpu",
    tensorflow=tf.__version__,
    output_shape=list(value.shape),
    gradient_finite=True,
    diagnostic_copies=2,
    formal_copies=20,
)
out = Path(os.environ.get("BSR_WORKSPACE", "/home/jovyan/work/bsr")) / "validation"
out.mkdir(parents=True, exist_ok=True)
(out / "operator_check.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
