# 中文阅读说明：TF检查点结构核验
# 输入/输出：检查模型文件与变量命名是否符合加载约定。
# 核对重点：文件可读不等于干净准确率或攻击ASR已经验证。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Inspect all eight downloaded TF checkpoints; optionally restore a model and infer one image."""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "upstream"))
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
from assets import CKPTS

SCOPES = [
    "InceptionV3",
    "InceptionV4",
    "InceptionResnetV2",
    "resnet_v2_101",
    "Ens3AdvInceptionV3",
    "Ens4AdvInceptionV3",
    "EnsAdvInceptionResnetV2",
    "AdvInceptionV3",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--infer-model", default=None)
    a = p.parse_args()
    report = []
    for name, scope in zip(CKPTS + ["adv_inception_v3_rename.ckpt"], SCOPES):
        reader = tf.train.load_checkpoint(str(ROOT / "assets/models" / name))
        shapes = reader.get_variable_to_shape_map()
        assert any(k.startswith(scope + "/") for k in shapes), "Unexpected scope " + name
        classifier = [
            dict(name=k, shape=v)
            for k, v in shapes.items()
            if ("Logits" in k or "logits" in k) and v and v[-1] == 1001
        ]
        assert classifier, "Missing 1001-class classifier " + name
        # Load every tensor once: catches corrupt data shards, rather than only parsing the index.
        for key in shapes:
            reader.get_tensor(key)
        report.append(
            dict(
                checkpoint=name,
                scope=scope,
                n_tensors=len(shapes),
                classifier=classifier,
                all_tensors_read=True,
            )
        )
        print("READ OK", name, len(shapes), flush=True)
    if a.infer_model:
        import numpy as np
        from PIL import Image
        import tf_slim as slim
        from evaluate import SPECS

        fn, scope, varscope, ckpt, key = SPECS[a.infer_model]
        x = tf.placeholder(tf.float32, [None, 299, 299, 3])
        with slim.arg_scope(scope()):
            _, ends = fn(x, num_classes=1001, is_training=False, scope=varscope)
        pred = tf.argmax(ends[key], 1)
        saver = tf.train.Saver(slim.get_model_variables(scope=varscope))
        f = sorted((ROOT / "assets/dev_data/val_rs").glob("*.png"))[0]
        im = np.asarray(Image.open(f), dtype=np.float32)[None] / 127.5 - 1
        with tf.Session() as sess:
            saver.restore(sess, str(ROOT / "assets/models" / ckpt))
            v = sess.run(pred, {x: im})
            print("INFER", f.name, v.tolist(), flush=True)
        report.append(dict(inference_model=a.infer_model, filename=f.name, prediction=v.tolist()))
    out = ROOT / "validation"
    out.mkdir(exist_ok=True)
    (out / "checkpoints.json").write_text(
        json.dumps(dict(tensorflow=tf.__version__, checks=report), indent=2)
    )


if __name__ == "__main__":
    main()
