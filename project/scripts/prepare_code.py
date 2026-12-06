# 中文阅读说明：固定作者代码的兼容准备
# 输入/输出：从上游快照生成适配TF2.5兼容图模式的运行文件。
# 核对重点：修改来源、命名和兼容层均应留痕，不悄悄替换论文算法。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Create auditable runnable copies; never modify upstream."""
from pathlib import Path
import difflib

root = Path(__file__).resolve().parents[1]
dst = root / "runtime"
dst.mkdir(exist_ok=True)
s = (root / "upstream/mi_bsr.py").read_text(encoding="utf-8")
s = (
    s.replace("np.random.seed(0)", "np.random.seed(int(os.environ.get('BSR_SEED', '0')))")
    .replace("tf.set_random_seed(0)", "tf.set_random_seed(int(os.environ.get('BSR_SEED', '0')))")
    .replace("random.seed(0)", "random.seed(int(os.environ.get('BSR_SEED', '0')))")
)
s = s.replace(
    "tf.gfile.Glob(os.path.join(input_dir, '*'))",
    "sorted(tf.gfile.Glob(os.path.join(input_dir, '*')))",
)
s = s.replace(
    "tf.gfile.Open(os.path.join(output_dir, filename), 'w')",
    "tf.gfile.Open(os.path.join(output_dir, filename), 'wb')",
)
s = s.replace(
    "imsave(f, (images[i, :, :, :] + 1.0) * 0.5, format='png')",
    "imsave(f, img_as_ubyte(np.clip((images[i, :, :, :] + 1.0) * 0.5, 0, 1)), format='png')",
)
s = s.replace(
    "print('{:.2f}'.format(l2_diff * FLAGS.batch_size / 1000))",
    "print('Image generation finished. Per-image L2 and Linf are recorded by scripts/evaluate.py.')",
)
# Graph-local seed is necessary because main creates a fresh graph.
s = s.replace(
    "with tf.Graph().as_default():",
    "with tf.Graph().as_default():\n        tf.set_random_seed(int(os.environ.get('BSR_SEED', '0')))",
)
s = s.replace("'./dev_data/val_rs.csv'", "os.environ.get('BSR_LABELS', './dev_data/val_rs.csv')")
s = s.replace(
    "pred = tf.argmax(end_points_v3['Predictions'], 1)",
    "pred = (tf.placeholder(tf.int64, shape=[FLAGS.batch_size], name='attack_ground_truth') if os.environ.get('BSR_LABEL_MODE') == 'truth' else tf.argmax(end_points_v3['Predictions'], 1))",
)
s = s.replace(
    "adv_images = sess.run(x_adv, feed_dict={x_input: images})",
    "feed = {x_input: images}\n                if os.environ.get('BSR_LABEL_MODE') == 'truth':\n                    feed[pred] = np.asarray([f2l[f] for f in filenames] + [0] * (FLAGS.batch_size - len(filenames)), dtype=np.int64)\n                adv_images = sess.run(x_adv, feed_dict=feed)",
)
s = s.replace(
    "return tf.concat([shuffle_rotate(x) for i in range(FLAGS.num_copies)],axis=0)",
    "return tf.concat([(x if os.environ.get('BSR_METHOD') == 'MI' else shuffle(x) if os.environ.get('BSR_METHOD') == 'BS' else shuffle_rotate(x)) for i in range(FLAGS.num_copies)],axis=0)",
)
# BR retains the sampled partition, but uses identity permutations in shuffle_rotate only.
start = s.index("def shuffle_rotate(")
end = s.index("\ndef admix", start)
block = s[start:end].replace(
    "rands = tf.truncated_normal",
    "if os.environ.get('BSR_METHOD') == 'BR':\n        width_perm, height_perm = np.arange(num_block), np.arange(num_block)\n    rands = tf.truncated_normal",
)
s = s[:start] + block + s[end:]
# Optional bounded angle variant is a declared protocol choice, not the author's code default.
s = s.replace(
    "tf.truncated_normal([tf.shape(x)[0]], stddev=FLAGS.max_angles)",
    "(tf.random_uniform([tf.shape(x)[0]], -FLAGS.max_angles, FLAGS.max_angles) if os.environ.get('BSR_ANGLE_MODE') == 'uniform' else tf.truncated_normal([tf.shape(x)[0]], stddev=FLAGS.max_angles))",
)
s = s.replace("return x_h_perm\n\ndef admix", "return x_h_perm\n\ndef admix")
# Opt-in boundary extension, recorded by run.sh. Default author expression is retained.
s = s.replace(
    "noise = noise / tf.reduce_mean(tf.abs(noise), [1, 2, 3], keep_dims=True)",
    """if os.environ.get('BSR_ZERO_GRAD_POLICY', 'error') == 'zero':
        noise = tf.check_numerics(noise, 'nonfinite raw attack gradient')
        norm = tf.check_numerics(tf.reduce_mean(tf.abs(noise), [1, 2, 3], keep_dims=True), 'nonfinite gradient norm')
        zero = tf.equal(norm, 0)
        noise = noise / tf.where(zero, tf.ones_like(norm), norm)
        noise = noise * tf.cast(tf.logical_not(zero), noise.dtype)
        noise = tf.cond(tf.reduce_any(zero), lambda: tf.Print(noise, [i, tf.reshape(tf.where(tf.reshape(zero, [-1])), [-1])], message='ZERO_GRADIENT_POLICY_ZERO iteration,batch_indices: ', summarize=64), lambda: noise)
    else:
        noise = noise / tf.reduce_mean(tf.abs(noise), [1, 2, 3], keep_dims=True)""",
)
variants = {
    "inception_v3": (
        "inception_v3.inception_v3_arg_scope()",
        "inception_v3.inception_v3(",
        "InceptionV3",
    ),
    "inception_v4": (
        "inception_v4.inception_v4_arg_scope()",
        "inception_v4.inception_v4(",
        "InceptionV4",
    ),
    "inception_resnet_v2": (
        "inception_resnet_v2.inception_resnet_v2_arg_scope()",
        "inception_resnet_v2.inception_resnet_v2(",
        "InceptionResnetV2",
    ),
    "resnet_v2": ("resnet_v2.resnet_arg_scope()", "resnet_v2.resnet_v2_101(", "resnet_v2"),
}
for name, (scope, fn, varscope) in variants.items():
    t = s.replace("inception_v3.inception_v3_arg_scope()", scope).replace(
        "inception_v3.inception_v3(", fn
    )
    t = t.replace("scope='InceptionV3'", "scope='" + varscope + "'")
    t = t.replace(
        "s1.restore(sess, model_checkpoint_map['inception_v3'])",
        "s1.restore(sess, model_checkpoint_map['" + name + "'])",
    )
    if name == "resnet_v2":
        t = t.replace("end_points_v3['Predictions']", "end_points_v3['predictions']")
    (dst / ("attack_" + name + ".py")).write_text(t, encoding="utf-8")
(dst / "changes.diff").write_text(
    "".join(
        difflib.unified_diff(
            (root / "upstream/mi_bsr.py").read_text(encoding="utf-8").splitlines(True),
            s.splitlines(True),
            fromfile="upstream/mi_bsr.py",
            tofile="runtime/attack_inception_v3.py",
        )
    ),
    encoding="utf-8",
)
print("Prepared four source-model launchers in runtime/")
