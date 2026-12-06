# 中文阅读说明：单源攻击的核心图计算
# 输入/输出：加载固定的作者变换函数和分类器，逐批优化输入扰动并保存PNG。
# 核对重点：不训练模型权重；BSR使用20份变换、10轮优化，默认源预测标签。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""TF-Slim Table 1/2 integration. See configs/attack_protocols.json for evidence limits.

BSR transformations are compiled directly from the pinned author's functions.
Admix intentionally follows the author's gradient aggregation, stopping the
gradient through the admixed donor rather than differentiating a new objective.
"""
import argparse, ast, csv, json, os, random, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "upstream"))
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
import tensorflow_addons as tfa
import scipy.stats as st
from types import SimpleNamespace
from evaluate import SPECS
import tf_slim as slim

BASE = ["DIM", "TIM", "SIM", "Admix", "BSR", "MI", "BS", "BR", "Admix-TI-DIM"]
COMPOSE = ["BSR-DIM", "BSR-TIM", "BSR-SIM", "BSR-Admix", "BSR-TI-DIM", "BSR-SI-TI-DIM"]
BLOCKED = ["PAM", "BSR-PAM", "PAM-TI-DIM"]


# 从固定上游源码抽取函数定义，避免重新手写BSR造成算法漂移。
def author_functions(flags):
    tree = ast.parse((ROOT / "upstream/mi_bsr.py").read_text(encoding="utf-8"))
    names = {"get_length", "shuffle", "shuffle_rotate", "BSR", "admix", "input_diversity", "gkern"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = dict(np=np, tf=tf, tfa=tfa, FLAGS=flags, st=st)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "pinned_bsr_functions", "exec"), ns)
    return ns


def main():
    # Explicit numerical boundary policy; error retains the diagnostic strict mode.
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=BASE + COMPOSE + BLOCKED)
    p.add_argument("--source", default="inception_v3", choices=list(SPECS)[:4])
    p.add_argument("--data", default=str(ROOT / "assets/dev_data"))
    p.add_argument("--output", required=True)
    p.add_argument("--batch", type=int)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--copies", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gradient-chunk", type=int, default=0)
    p.add_argument("--allow-unverified-composition", action="store_true")
    p.add_argument("--zero-gradient-policy", choices=["error", "zero"], default="error")
    a = p.parse_args()
    if a.method in BLOCKED:
        raise SystemExit(
            "PAM blocked: author repository contains no implementation; original semantics predictor and BSR 3-path recipe unavailable. No substitute is generated."
        )
    if a.method in COMPOSE and not a.allow_unverified_composition:
        raise SystemExit(
            "The authors did not publish this BSR combination recipe. Adapter exists for diagnostic use only; --allow-unverified-composition records this limitation. It is not a strict-paper result."
        )
    assert a.iterations > 0 and a.copies > 0 and a.gradient_chunk >= 0
    batch = (
        a.batch
        if a.batch is not None
        else (8 if "Admix" in a.method else 10 if a.method in ["DIM", "TIM", "SIM"] else 5)
    )
    assert batch > 0
    data = Path(a.data)
    run = Path(a.output)
    out = run / "adversarial"
    out.mkdir(parents=True, exist_ok=True)
    assert not any(out.iterdir()), "Refusing to mix with existing adversarial images"
    rows = sorted(csv.DictReader((data / "val_rs.csv").open()), key=lambda r: r["filename"])
    assert rows
    assert (
        len(rows) % batch == 0
    ), "Official full batches required: avoid zero-padded donors in Admix. Choose a batch dividing this subset."
    random.seed(a.seed)
    np.random.seed(a.seed)
    tf.set_random_seed(a.seed)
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
    fn, scope, varscope, ckpt, key = SPECS[a.source]

    # 复用分类器变量做前向推理，网络is_training=False，权重不会更新。
    def logits(inp):
        with slim.arg_scope(scope()):
            return fn(
                inp, num_classes=1001, is_training=False, scope=varscope, reuse=tf.AUTO_REUSE
            )[0]

    # 输入张量为[B,299,299,3]且归一化到[-1,1]；32/255对应uint8域的16像素预算。
    x0 = tf.placeholder(tf.float32, [batch, 299, 299, 3])
    y = tf.argmax(logits(x0), 1)
    eps = 32.0 / 255
    lo = tf.clip_by_value(x0 - eps, -1, 1)
    hi = tf.clip_by_value(x0 + eps, -1, 1)

    # 一次扰动迭代：构造变换副本、求梯度、归一化、累积动量并投影。
    def body(x, i, momentum):
        is_bsr = a.method.startswith("BSR")
        adm = "Admix" in a.method
        sim = adm or "SIM" in a.method or "-SI-" in a.method
        di = a.method == "DIM" or a.method.endswith("-DIM")
        ti = a.method in ["TIM", "BSR-TIM"] or "-TI-" in a.method
        # Admix从当前批次构造供体；后面的梯度聚合遵循原实现，不新增供体反向路径。
        donor = funcs["admix"](x) if adm else x
        if is_bsr:
            z = funcs["BSR"](donor)
        elif a.method == "BS":
            z = tf.concat([funcs["shuffle"](x) for _ in range(a.copies)], 0)
        elif a.method == "BR":
            # Existing validated BR launcher remains the official-function diagnostic path.
            raise ValueError("Use scripts/run.sh ... BR for the BR ablation")
        else:
            z = donor
        transformed = tf.concat([z / (2.0**j) for j in range(5)], 0) if sim else z
        # 副本数决定标签平铺次数。BSR、Admix和SI叠加时会显著放大中间张量。
        repeated = (
            (3 if adm else 1) * (a.copies if is_bsr or a.method == "BS" else 1) * (5 if sim else 1)
        )
        inp = funcs["input_diversity"](transformed) if di else transformed
        all_labels = tf.tile(y, [repeated])
        # gradient_chunk控制一次送入分类器的副本数，不能直接减少正式变换副本总数。
        if a.gradient_chunk:
            total = batch * repeated
            ta = tf.TensorArray(
                tf.float32, size=0, dynamic_size=True, infer_shape=False, clear_after_read=False
            )

            # 只分批做分类器前后向，损失按总副本数归一化，再回传同一变换图。
            def chunk_body(offset, index, buffer):
                count = tf.minimum(a.gradient_chunk, total - offset)
                chunk = inp[offset : offset + count]
                chunk.set_shape([None, 299, 299, 3])
                chunk_loss = tf.reduce_sum(
                    tf.nn.sparse_softmax_cross_entropy_with_logits(
                        labels=all_labels[offset : offset + count], logits=logits(chunk)
                    )
                ) / float(total)
                gradient = tf.gradients(chunk_loss, chunk)[0]
                return offset + count, index + 1, buffer.write(index, gradient)

            _, _, ta = tf.while_loop(
                lambda offset, index, buffer: offset < total,
                chunk_body,
                [tf.constant(0), tf.constant(0), ta],
                parallel_iterations=1,
                back_prop=False,
            )
            gin = ta.concat()
            gin.set_shape(inp.shape)
            # Backpropagate the accumulated input gradient through exactly the same DI/BSR/SI transforms.
            grad_transformed = tf.gradients(inp, transformed, grad_ys=gin)[0] if di else gin
        else:
            loss = tf.reduce_mean(
                tf.nn.sparse_softmax_cross_entropy_with_logits(
                    labels=all_labels, logits=logits(inp)
                )
            )
            grad_transformed = tf.gradients(loss, transformed)[0]
        if adm:
            g = grad_transformed
            g = tf.reduce_mean(
                tf.stack(tf.split(g, 5))
                * tf.constant([1.0, 0.5, 0.25, 0.125, 0.0625])[:, None, None, None, None],
                axis=0,
            )
            if is_bsr:
                g = tf.gradients(z, donor, grad_ys=g)[0]
            g = tf.reduce_sum(tf.stack(tf.split(g, 3)), axis=0)
        else:
            g = tf.gradients(transformed, x, grad_ys=grad_transformed)[0]
        if ti:
            k = funcs["gkern"](7, 3).astype(np.float32)
            k = np.stack([k, k, k]).swapaxes(2, 0)[..., None]
            g = tf.nn.depthwise_conv2d(g, k, [1, 1, 1, 1], padding="SAME")
        # Explicitly record the extension of the author's undefined zero-norm case.
        # Nonzero denominators use the same division; NaN/Inf are still errors.
        # 先拒绝NaN/Inf，再处理梯度范数为0的情况；不能把非有限值直接转成PNG。
        g = tf.check_numerics(g, "BSR_DIAGNOSTIC: nonfinite raw attack gradient")
        norm = tf.check_numerics(
            tf.reduce_mean(tf.abs(g), [1, 2, 3], keepdims=True),
            "BSR_DIAGNOSTIC: nonfinite gradient norm",
        )
        if a.zero_gradient_policy == "error":
            guard = tf.Assert(
                tf.reduce_all(norm > 0),
                [
                    "BSR_DIAGNOSTIC: zero gradient norm before normalization; method",
                    a.method,
                    "source",
                    a.source,
                    "iteration",
                    i,
                    "norms",
                    norm,
                ],
                summarize=64,
            )
            with tf.control_dependencies([guard]):
                g = g / norm
        else:
            zero = tf.equal(norm, 0)
            g = g / tf.where(zero, tf.ones_like(norm), norm)
            g = g * tf.cast(tf.logical_not(zero), g.dtype)
            g = tf.cond(
                tf.reduce_any(zero),
                lambda: tf.Print(
                    g,
                    [i, tf.reshape(tf.where(tf.reshape(zero, [-1])), [-1])],
                    message="ZERO_GRADIENT_POLICY_ZERO iteration,batch_indices: ",
                    summarize=64,
                ),
                lambda: g,
            )
        # 动量系数固定为1。正负符号确定更新方向，lo/hi把结果限制在原图扰动范围内。
        m = momentum + g
        return tf.clip_by_value(x + (eps / a.iterations) * tf.sign(m), lo, hi), i + 1, m

    adv, _, _ = tf.while_loop(
        lambda x, i, m: i < a.iterations,
        body,
        [x0, tf.constant(0), tf.zeros_like(x0)],
        parallel_iterations=1,
    )
    saver = tf.train.Saver(slim.get_model_variables(scope=varscope))
    cfg = tf.ConfigProto()
    cfg.gpu_options.allow_growth = True
    config = dict(
        method=a.method,
        source=a.source,
        batch=batch,
        gradient_chunk=a.gradient_chunk,
        epsilon_uint8=16,
        iterations=a.iterations,
        momentum=1,
        bsr_blocks=2,
        bsr_copies=a.copies,
        bsr_angle_stddev_rad=0.2,
        di_probability=0.5,
        di_resize=331,
        ti_kernel=7,
        scale_copies=5,
        admix_images=3,
        admix_strength=0.2,
        seed=a.seed,
        label_mode="source_prediction",
        composition_order="Admix -> BSR -> SI -> DI; TI on gradient",
        protocol_status=(
            "unverified_author_combination"
            if a.method in COMPOSE
            else "published_components_with_BSR_paper_parameters"
        ),
        n=len(rows),
    )
    config.update(
        zero_gradient_policy=a.zero_gradient_policy,
        numerical_extension=(
            "zero gradient contributes zero; momentum retained"
            if a.zero_gradient_policy == "zero"
            else "undefined zero norm rejected"
        ),
    )
    (run / "config.json").write_text(json.dumps(config, indent=2))
    start = time.perf_counter()
    with tf.Session(config=cfg) as sess:
        saver.restore(sess, str(ROOT / "assets/models" / ckpt))
        for offset in range(0, len(rows), batch):
            rr = rows[offset : offset + batch]
            im = np.stack(
                [
                    np.asarray(Image.open(data / "val_rs" / r["filename"]), dtype=np.float32)
                    for r in rr
                ]
            )
            diagnostic = dict(
                method=a.method,
                source=a.source,
                batch_offset=offset,
                filenames=[r["filename"] for r in rr],
                epsilon_uint8=16,
            )

            # 保存出错批次和中间值，帮助定位NaN或PNG扰动越界，随后由调用处报错。
            def fail_numeric(reason, value=None):
                diagnostic["reason"] = reason
                arrays = dict(clean_uint8=im.astype(np.uint8))
                if value is not None:
                    arrays["adv_normalized"] = value
                    diagnostic["nonfinite_values"] = int(np.count_nonzero(~np.isfinite(value)))
                np.savez_compressed(str(run / "numeric_failure.npz"), **arrays)
                (run / "numeric_failure.json").write_text(json.dumps(diagnostic, indent=2))
                print("NUMERIC_FAILURE", json.dumps(diagnostic), flush=True)

            try:
                v = sess.run(adv, {x0: im / 127.5 - 1})
            except tf.errors.InvalidArgumentError as exc:
                fail_numeric(str(exc))
                raise
            if not np.isfinite(v).all():
                fail_numeric("Nonfinite adversarial tensor before uint8 conversion", v)
                raise FloatingPointError("See numeric_failure.json / .npz; no invalid images saved")
            # [-1,1]还原到[0,255]，先四舍五入再转uint8，防止截断引入额外像素偏差。
            saved = np.rint(np.clip((v + 1) * 127.5, 0, 255)).astype(np.uint8)
            # 保存前在真实PNG像素域检查L∞≤16；超限即保存诊断并停止。
            linf = float(np.max(np.abs(saved.astype(np.float32) - im)))
            if linf > 16:
                diagnostic["saved_linf_uint8"] = linf
                diagnostic["raw_linf_uint8"] = float(np.max(np.abs((v + 1) * 127.5 - im)))
                fail_numeric("Saved PNG would exceed epsilon=16", v)
                raise AssertionError("PNG perturbation exceeds 16; see numeric_failure.json / .npz")
            for r, image in zip(rr, saved):
                Image.fromarray(image).save(out / r["filename"])
            print("generated", offset + len(rr), "/", len(rows), flush=True)
    (run / "attack_seconds.txt").write_text(str(time.perf_counter() - start))
    (run / "ATTACK_COMPLETE").touch()


if __name__ == "__main__":
    main()
