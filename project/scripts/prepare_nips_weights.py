# 中文阅读说明：NIPS防御权重命名准备
# 输入/输出：处理预训练检查点，使变量作用域与实际防御网络对应。
# 核对重点：原始权重来源及变换后的变量对应需可核查。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Reuse identical tensors under original variable scopes required by NIPS-r3.

No model is retrained and no weights are numerically converted.
"""
import json, tarfile
from pathlib import Path
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / "assets/defenses/nips_r3"
    out.mkdir(parents=True, exist_ok=True)
    previous = out / "conversion_report.json"
    report = json.loads(previous.read_text()) if previous.exists() else []
    for archive in out.glob("*.tar.gz"):
        with tarfile.open(archive, "r:gz") as tar:
            for m in tar.getmembers():
                if m.isfile() and (
                    Path(m.name).name.endswith(".ckpt") or ".ckpt." in Path(m.name).name
                ):
                    dst = out / Path(m.name).name
                    if not dst.exists():
                        with tar.extractfile(m) as src, dst.open("wb") as f:
                            for chunk in iter(lambda: src.read(8 * 1024 * 1024), b""):
                                f.write(chunk)
                    report.append(dict(archive=archive.name, member=m.name, file=dst.name))
    pairs = [
        (
            "ens_adv_inception_resnet_v2_rename.ckpt",
            "EnsAdvInceptionResnetV2",
            "InceptionResnetV2",
            "ens_adv_inception_resnet_v2.ckpt",
        ),
        ("adv_inception_v3_rename.ckpt", "AdvInceptionV3", "InceptionV3", "adv_inception_v3.ckpt"),
    ]
    for src, prefix, replacement, dst in pairs:
        target = out / dst
        if target.with_suffix(target.suffix + ".index").exists():
            continue
        reader = tf.train.load_checkpoint(str(ROOT / "assets/models" / src))
        variables = {}
        with tf.Graph().as_default():
            for key in reader.get_variable_to_shape_map():
                name = (
                    key.replace(prefix + "/", replacement + "/", 1)
                    if key.startswith(prefix + "/")
                    else key
                )
                variables[name] = tf.Variable(reader.get_tensor(key), name=name, trainable=False)
            saver = tf.train.Saver(variables)
            with tf.Session() as sess:
                sess.run(tf.global_variables_initializer())
                saver.save(sess, str(target), write_meta_graph=False, write_state=False)
        check = tf.train.load_checkpoint(str(target))
        import numpy as np

        for key in reader.get_variable_to_shape_map():
            name = (
                key.replace(prefix + "/", replacement + "/", 1)
                if key.startswith(prefix + "/")
                else key
            )
            assert np.array_equal(check.get_tensor(name), reader.get_tensor(key))
        report.append(
            dict(
                source=src,
                target=dst,
                old_scope=prefix,
                new_scope=replacement,
                all_tensors_equal=True,
            )
        )
    report = list({json.dumps(row, sort_keys=True): row for row in report}.values())
    (out / "conversion_report.json").write_text(json.dumps(report, indent=2))
    print("NIPS-r3 weights ready")


if __name__ == "__main__":
    main()
