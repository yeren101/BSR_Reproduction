# 中文阅读说明：组合方法和四模型集成攻击
# 输入/输出：读取方法名称、源模型和数据，输出对抗PNG、配置与代码快照。
# 核对重点：顺序按名称执行；TI在反向传播中卷积梯度，paper_exact=False。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""User-authorized recipes. Core published-code launcher is kept separate.

TI is an identity forward operator with a Gaussian convolution in its VJP.
Ensemble uses mean CE losses, evaluated model-by-model in each input chunk.
"""
import argparse, csv, json, random, time
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
import tensorflow_addons as tfa
import tf_slim as slim
from types import SimpleNamespace
from evaluate import ROOT, SPECS
from attack_table12 import author_functions
from adaptive_geometry import plan, transform_tf


# 把名称拆成阶段；TIM/SIM/DIM映射成TI/SI/DI，Admix附带尺度变换。
def recipe(method):
    tokens = method.split("-")
    result = []
    aliases = {"DIM": "DI", "TIM": "TI", "SIM": "SI"}
    for token in tokens:
        if token not in ["BSR", "Admix", "SI", "TI", "DIM", "TIM", "SIM", "MI"]:
            raise ValueError("Unavailable method component: " + token)
        result.append(aliases.get(token, token))
        if token == "Admix":
            result.append("SI")
    return [s for s in result if s != "MI"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True)
    p.add_argument("--source", choices=list(SPECS)[:4] + ["ensemble"], default="inception_v3")
    p.add_argument("--data", default=str(ROOT / "assets/dev_data"))
    p.add_argument("--output", required=True)
    p.add_argument("--batch", type=int)
    p.add_argument("--copies", type=int, default=20)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--gradient-chunk", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--cut-policy",
        choices=[
            "random",
            "random_control",
            "subject",
            "features",
            "feature_spread",
            "hybrid",
            "hybrid_control",
        ],
        default="random",
    )
    p.add_argument("--attention-cache")
    p.add_argument("--part-boxes")
    p.add_argument("--zero-gradient-policy", choices=["error", "zero"], default="zero")
    a = p.parse_args()
    stages = recipe(a.method)
    assert a.iterations > 0 and a.copies > 0 and a.gradient_chunk >= 0
    if a.cut_policy != "random" and "BSR" not in stages:
        raise ValueError("Adaptive cuts require a BSR stage")
    batch = a.batch or (8 if "Admix" in stages else 5 if "BSR" in stages else 10)
    data = Path(a.data)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    (out / "adversarial").mkdir()
    rows = sorted(csv.DictReader((data / "val_rs.csv").open()), key=lambda r: r["filename"])
    assert len(rows) % batch == 0
    random.seed(a.seed)
    np.random.seed(a.seed)
    tf.set_random_seed(a.seed)
    models = list(SPECS)[:4] if a.source == "ensemble" else [a.source]

    def net(name, inp):
        fn, scope, varscope, _, _ = SPECS[name]
        with slim.arg_scope(scope()):
            return fn(
                inp, num_classes=1001, is_training=False, scope=varscope, reuse=tf.AUTO_REUSE
            )[0]

    # 集成标签取四模型干净logits均值的argmax；单源模式只使用该源预测。
    x0 = tf.placeholder(tf.float32, [batch, 299, 299, 3])
    label = tf.stop_gradient(
        tf.argmax(tf.add_n([net(name, x0) for name in models]) / len(models), 1)
    )
    bounds = None
    all_cuts = None
    random_copies = (
        max(1, int(round(0.7 * a.copies)))
        if a.cut_policy in ["hybrid", "hybrid_control"] and a.copies > 1
        else 0
    )
    adaptive_copies = (
        a.copies - random_copies if a.cut_policy in ["hybrid", "hybrid_control"] else a.copies
    )
    if a.cut_policy != "random":
        if not a.attention_cache:
            raise ValueError("--attention-cache required")
        cache = Path(a.attention_cache)
        meta = json.loads((cache / "manifest.json").read_text())
        expected = "inception_v3" if a.source == "ensemble" else a.source
        if meta["source"] != expected or not (cache / "COMPLETE").is_file():
            raise ValueError(
                "Cache must use the selected source, or Inc-v3 for ensemble; must be COMPLETE"
            )
        if Path(meta["clean_data"]).resolve() != data.resolve():
            raise ValueError("Attention cache belongs to a different data directory")
        heat = [np.load(cache / "heatmaps" / (Path(r["filename"]).stem + ".npy")) for r in rows]
        fine = [np.load(cache / "features" / (Path(r["filename"]).stem + ".npy")) for r in rows]
        boxes = json.loads(Path(a.part_boxes).read_text()) if a.part_boxes else None
        all_cuts, records = plan(
            heat,
            [r["filename"] for r in rows],
            adaptive_copies,
            a.seed,
            (
                "features"
                if a.cut_policy == "hybrid"
                else "random_control" if a.cut_policy == "hybrid_control" else a.cut_policy
            ),
            fine,
            boxes,
        )
        if a.cut_policy in ["hybrid", "hybrid_control"]:
            for record in records:
                record.update(
                    copy=record["copy"] + random_copies,
                    branch="adaptive",
                    mixture_random_copies=random_copies,
                    mixture_adaptive_copies=adaptive_copies,
                )
        (out / "cut_records.json").write_text(json.dumps(records, indent=2))
        bounds = tf.placeholder(tf.int32, [batch, adaptive_copies, 2])
    flags = SimpleNamespace(
        num_block=2,
        num_copies=a.copies,
        max_angles=0.2,
        portion=0.2,
        size=3,
        image_width=299,
        image_height=299,
        image_resize=331,
        prob=0.5,
    )
    funcs = author_functions(flags)
    k = funcs["gkern"](7, 3).astype("float32")
    kernel = tf.constant(np.repeat(k[:, :, None, None], 3, axis=2))

    @tf.custom_gradient
    # 前向保持像素不变，反向对输入梯度做7×7高斯卷积。
    def ti_marker(value):
        return tf.identity(value), lambda dy: tf.nn.depthwise_conv2d(
            dy, kernel, [1, 1, 1, 1], padding="SAME"
        )

    # BSR-SI-TI-DIM按名称顺序组织，TI只改变反向梯度。
    # 严格按已记录的stages顺序构造副本，同时累计标签重复次数。
    def transformed(x):
        value = x
        repeat = 1
        for stage in stages:
            if stage == "BSR":
                if a.cut_policy == "random":
                    value = funcs["BSR"](value)
                elif a.cut_policy in ["hybrid", "hybrid_control"]:
                    adaptive = transform_tf(tf, tfa, value, bounds, adaptive_copies, a.seed)
                    if random_copies:
                        flags.num_copies = random_copies
                        original = funcs["BSR"](value)
                        flags.num_copies = a.copies
                        value = tf.concat([original, adaptive], 0)
                    else:
                        value = adaptive
                else:
                    value = transform_tf(tf, tfa, value, bounds, a.copies, a.seed)
                repeat *= a.copies
            elif stage == "Admix":
                # Donors from the original B-sized group, after preceding transforms.
                # Donor contribution is detached, including any preceding BSR graph.
                groups = tf.split(value, repeat)
                mixed = []
                for _ in range(3):
                    mixed.extend(
                        group
                        + 0.2
                        * tf.stop_gradient(tf.gather(group, tf.random_shuffle(tf.range(batch))))
                        for group in groups
                    )
                value = tf.concat(mixed, 0)
                repeat *= 3
            elif stage == "SI":
                value = tf.concat([value / (2.0**j) for j in range(5)], 0)
                repeat *= 5
            elif stage == "TI":
                value = ti_marker(value)
            elif stage == "DI":
                value = funcs["input_diversity"](value)
        return value, repeat

    # 模型输入是[-1,1]，所以像素域16/255的预算在这里乘2。
    eps = 32.0 / 255
    lo = tf.maximum(x0 - eps, -1.0)
    hi = tf.minimum(x0 + eps, 1.0)

    # 执行一轮扩展攻击，最后只更新输入扰动，不更新分类器参数。
    def iteration(x, i, m):
        inp, repeat = transformed(x)
        labels = tf.tile(label, [repeat])
        total = batch * repeat

        # 逐个模型累加交叉熵梯度，实现等权损失集成并降低峰值显存。
        def model_gradient(part, ys):
            accumulated = None
            for name in models:
                with tf.control_dependencies([] if accumulated is None else [accumulated]):
                    loss = tf.reduce_sum(
                        tf.nn.sparse_softmax_cross_entropy_with_logits(
                            labels=ys, logits=net(name, tf.identity(part))
                        )
                    ) / float(total * len(models))
                    grad = tf.gradients(loss, part)[0]
                    accumulated = grad if accumulated is None else accumulated + grad
            return accumulated

        if a.gradient_chunk:
            buffer = tf.TensorArray(
                tf.float32, size=0, dynamic_size=True, infer_shape=False, clear_after_read=False
            )

            def chunk(offset, index, buffer):
                count = tf.minimum(a.gradient_chunk, total - offset)
                part = inp[offset : offset + count]
                part.set_shape([None, 299, 299, 3])
                return (
                    offset + count,
                    index + 1,
                    buffer.write(index, model_gradient(part, labels[offset : offset + count])),
                )

            _, _, buffer = tf.while_loop(
                lambda offset, index, buffer: offset < total,
                chunk,
                [tf.constant(0), tf.constant(0), buffer],
                parallel_iterations=1,
                back_prop=False,
            )
            gin = buffer.concat()
            gin.set_shape(inp.shape)
        else:
            gin = model_gradient(inp, labels)
        g = tf.check_numerics(tf.gradients(inp, x, grad_ys=gin)[0], "Nonfinite attack gradient")
        norm = tf.reduce_mean(tf.abs(g), [1, 2, 3], keepdims=True)
        zero = tf.equal(norm, 0)
        if a.zero_gradient_policy == "error":
            with tf.control_dependencies([tf.Assert(tf.reduce_all(norm > 0), [i, norm])]):
                g = g / norm
        else:
            g = (g / tf.where(zero, tf.ones_like(norm), norm)) * tf.cast(
                tf.logical_not(zero), g.dtype
            )
            g = tf.cond(
                tf.reduce_any(zero),
                lambda: tf.Print(
                    g, [i, tf.where(tf.reshape(zero, [-1]))], message="ZERO_GRADIENT_POLICY_ZERO "
                ),
                lambda: g,
            )
        m = m + g
        return tf.clip_by_value(x + eps / a.iterations * tf.sign(m), lo, hi), i + 1, m

    adv, _, _ = tf.while_loop(
        lambda x, i, m: i < a.iterations,
        iteration,
        [x0, tf.constant(0), tf.zeros_like(x0)],
        parallel_iterations=1,
    )
    # 所有补充组合约定进入config，paper_exact=False不能改成严格作者配置。
    config = dict(
        vars(a),
        random_copies=random_copies,
        adaptive_copies=adaptive_copies,
        n=len(rows),
        batch=batch,
        stages=stages,
        epsilon_uint8=16,
        momentum=1,
        di_probability=0.5,
        ti_kernel=7,
        ti_position="identity forward marker at named position; convolution in VJP",
        ensemble_fusion="mean per-model CE; label argmax of mean clean logits",
        auxiliary_logits=False,
        recipe_origin="user authorized name-order protocol",
        paper_exact=False,
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "labels.csv").write_bytes((data / "val_rs.csv").read_bytes())
    (out / "attack_extended_snapshot.py").write_bytes(Path(__file__).read_bytes())
    for dependency in ["adaptive_geometry.py", "attack_table12.py"]:
        (out / (dependency + ".snapshot")).write_bytes((ROOT / "scripts" / dependency).read_bytes())
    if a.attention_cache:
        (out / "attention_manifest.json").write_bytes(
            (Path(a.attention_cache) / "manifest.json").read_bytes()
        )
    savers = [
        (
            tf.train.Saver(slim.get_model_variables(scope=SPECS[name][2])),
            ROOT / "assets/models" / SPECS[name][3],
        )
        for name in models
    ]
    cfg = tf.ConfigProto()
    cfg.gpu_options.allow_growth = True
    start = time.time()
    with tf.Session(config=cfg) as sess:
        for saver, checkpoint in savers:
            saver.restore(sess, str(checkpoint))
        for offset in range(0, len(rows), batch):
            rr = rows[offset : offset + batch]
            images = np.stack(
                [
                    np.asarray(
                        Image.open(data / "val_rs" / r["filename"]).convert("RGB"), dtype="float32"
                    )
                    for r in rr
                ]
            )
            feed = {x0: images / 127.5 - 1}
            if bounds is not None:
                feed[bounds] = all_cuts[offset : offset + batch]
            values = sess.run(adv, feed)
            assert np.isfinite(values).all(), "nonfinite adv tensor"
            saved = np.rint(np.clip((values + 1) * 127.5, 0, 255)).astype("uint8")
            assert np.max(np.abs(saved.astype("float32") - images)) <= 16
            for row, image in zip(rr, saved):
                Image.fromarray(image).save(out / "adversarial" / row["filename"])
            print("generated", offset + len(rr), "/", len(rows), flush=True)
    (out / "attack_seconds.txt").write_text(str(time.time() - start))
    (out / "ATTACK_COMPLETE").touch()


if __name__ == "__main__":
    main()
