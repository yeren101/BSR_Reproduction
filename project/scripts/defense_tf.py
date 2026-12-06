# 中文阅读说明：TensorFlow防御预处理
# 输入/输出：封装FD、JPEG、位深等处理，并输出交给分类器的图像。
# 核对重点：预处理后的像素差不是原始攻击扰动；扰动约束要在防御前检查。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Author R&P recipe and explicit-config JPEG/Bit-RD evaluations using TF-Slim targets."""
import argparse, ast, csv, importlib.util, io, json, random, sys, types
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "upstream"))
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
import tf_slim as slim
from evaluate import SPECS


def load_source(name, path):
    m = types.ModuleType(name)
    exec(compile(Path(path).read_text(encoding="utf-8"), str(path), "exec"), m.__dict__)
    return m


def make_preprocessor(defense, bits=None, fd_border=None):
    """Return the deterministic defense used before classification. Inputs are float32 RGB, 0..255."""
    if defense == "FD":
        if fd_border != "edge304":
            raise ValueError("FD requires the explicit edge304 border recipe")
        fd = load_source("fd_author_port", ROOT / "runtime/defenses/fd/feature_distillation.py")

        def apply_fd(image):
            padded = np.pad(image / 255, ((0, 5), (0, 5), (0, 0)), mode="edge")
            return fd.FD_jpeg_encode(padded[None])[0, :299, :299] * 255

        return apply_fd
    if defense == "JPEG":

        def apply_jpeg(image):
            with io.BytesIO() as buffer:
                Image.fromarray(image.astype("uint8")).save(buffer, "JPEG", quality=75)
                buffer.seek(0)
                with Image.open(buffer) as decoded:
                    return np.asarray(decoded.convert("RGB"), dtype=np.float32)

        return apply_jpeg
    if defense == "Bit-RD" and bits:
        path = ROOT / "vendor/FeatureSqueezing/utils/squeeze.py"
        tree = ast.parse(path.read_text())
        nodes = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name in {"reduce_precision_py", "bit_depth_py"}
        ]
        namespace = {"np": np}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)

        def apply_bit_depth(image):
            return namespace["bit_depth_py"](image / 255, bits) * 255

        return apply_bit_depth
    raise ValueError("Unsupported deterministic defense or missing bit depth: " + defense)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--defense", choices=["R&P", "JPEG", "Bit-RD", "FD"], required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", choices=SPECS)
    p.add_argument("--bits", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repetitions", type=int, default=30)
    p.add_argument("--fd-border", choices=["edge304"])
    a = p.parse_args()
    if a.defense == "FD" and a.fd_border != "edge304":
        raise SystemExit(
            "FD needs explicit --fd-border edge304; this is a user-authorized border recipe, not a confirmed BSR setting"
        )
    if a.defense in ["JPEG", "Bit-RD", "FD"] and not a.model:
        raise SystemExit("--model required: choose and record the base classifier")
    if a.defense == "Bit-RD" and not a.bits:
        raise SystemExit("--bits required: BSR bit depth is not disclosed; no value is guessed")
    np.random.seed(a.seed)
    random.seed(a.seed)
    tf.set_random_seed(a.seed)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    labels = {r["filename"]: int(r["label"]) for r in csv.DictReader(open(a.labels))}
    files = sorted(Path(a.input).glob("*.png"))
    assert files
    if a.defense == "R&P":
        net = load_source(
            "author_rp_model", ROOT / "runtime/defenses/randomization/inception_resnet_v2.py"
        )
        tree = ast.parse((ROOT / "vendor/Randomization/defense.py").read_text())
        f = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "padding_layer_iyswim"
        )
        namespace = dict(tf=tf)
        exec(compile(ast.Module(body=[f], type_ignores=[]), "author_rp_padding", "exec"), namespace)
        x = tf.placeholder(tf.float32, [1, 299, 299, 3])
        size = tf.placeholder(tf.int32, [2])
        shape = tf.placeholder(tf.int32, [3])
        padded = namespace["padding_layer_iyswim"](
            tf.image.resize_images(x, size, method=tf.image.ResizeMethod.NEAREST_NEIGHBOR), shape
        )
        padded.set_shape([1, 331, 331, 3])
        with slim.arg_scope(net.inception_resnet_v2_arg_scope()):
            _, end = net.inception_resnet_v2(
                padded, num_classes=1001, is_training=False, create_aux_logits=True
            )
        probs = end["Predictions"] + 0.4 * end["AuxPredictions"]
        mapping = {
            v.op.name.replace("InceptionResnetV2/", "EnsAdvInceptionResnetV2/", 1): v
            for v in slim.get_model_variables()
        }
        saver = tf.train.Saver(mapping)
        checkpoint = ROOT / "assets/models/ens_adv_inception_resnet_v2_rename.ckpt"
    else:
        fn, scope, varscope, ckpt, key = SPECS[a.model]
        x = tf.placeholder(tf.float32, [None, 299, 299, 3])
        with slim.arg_scope(scope()):
            _, end = fn(x, num_classes=1001, is_training=False, scope=varscope)
        probs = end[key]
        saver = tf.train.Saver(slim.get_model_variables(scope=varscope))
        checkpoint = ROOT / "assets/models" / ckpt
    transform = (
        make_preprocessor(a.defense, bits=a.bits, fd_border=a.fd_border)
        if a.defense != "R&P"
        else None
    )
    rows = []
    cfg = tf.ConfigProto()
    cfg.gpu_options.allow_growth = True
    with tf.Session(config=cfg) as sess:
        saver.restore(sess, str(checkpoint))
        for file in files:
            image = np.asarray(Image.open(file).convert("RGB"), dtype=np.float32)
            if a.defense == "R&P":
                images = image[None] / 127.5 - 1
                final = np.zeros((1, 1001), dtype=np.float64)
                for _ in range(a.repetitions):
                    if np.random.randint(0, 2, size=1) == 1:
                        images = images[:, :, ::-1, :]
                    n = np.random.randint(310, 331)
                    final += sess.run(
                        probs,
                        {
                            x: images,
                            size: [n, n],
                            shape: [random.randint(0, 331 - n), random.randint(0, 331 - n), 331],
                        },
                    )
            else:
                image = transform(image)
                (out / "images").mkdir(exist_ok=True)
                (out / "processed_float").mkdir(exist_ok=True)
                Image.fromarray(np.rint(np.clip(image, 0, 255)).astype("uint8")).save(
                    out / "images" / file.name
                )
                np.save(out / "processed_float" / (file.stem + ".npy"), image)
                final = sess.run(probs, {x: image[None] / 127.5 - 1})
            pred = int(np.argmax(final, axis=1)[0])
            rows.append(dict(filename=file.name, label=labels[file.name], prediction=pred))
            print(file.name, pred, flush=True)
    with (out / "predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "metrics.json").write_text(
        json.dumps(
            dict(n=len(rows), asr=sum(r["prediction"] != r["label"] for r in rows) / len(rows)),
            indent=2,
        )
    )
    (out / "config.json").write_text(
        json.dumps(
            dict(
                vars(a),
                jpeg_quality=75,
                protocol_status="author operation deployed; BSR Table4 exact classifier/parameters not disclosed",
            ),
            indent=2,
        )
    )
    (out / "COMPLETE").touch()


if __name__ == "__main__":
    main()
