# 中文阅读说明：单个目标分类器的真实评测
# 输入/输出：读取保存的对抗PNG及其干净配对图，输出逐图CSV和统计JSON。
# 核对重点：ASR_all用全部图像作分母，ASR_clean_correct只用干净分类正确子集。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""One target model per process; raw predictions and metrics, including clean-conditioned ASR."""
import argparse, csv, json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "upstream"))
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
import tf_slim as slim
from nets import inception_v3, inception_v4, inception_resnet_v2, resnet_v2

# 每项依次给出网络、arg_scope、变量作用域、检查点文件与预测端点。0类是背景，真实标签为1–1000。
SPECS = {
    "inception_v3": (
        inception_v3.inception_v3,
        inception_v3.inception_v3_arg_scope,
        "InceptionV3",
        "inception_v3.ckpt",
        "Predictions",
    ),
    "inception_v4": (
        inception_v4.inception_v4,
        inception_v4.inception_v4_arg_scope,
        "InceptionV4",
        "inception_v4.ckpt",
        "Predictions",
    ),
    "inception_resnet_v2": (
        inception_resnet_v2.inception_resnet_v2,
        inception_resnet_v2.inception_resnet_v2_arg_scope,
        "InceptionResnetV2",
        "inception_resnet_v2_2016_08_30.ckpt",
        "Predictions",
    ),
    "resnet_v2": (
        resnet_v2.resnet_v2_101,
        resnet_v2.resnet_arg_scope,
        "resnet_v2_101",
        "resnet_v2_101.ckpt",
        "predictions",
    ),
    "ens3_adv_inception_v3": (
        inception_v3.inception_v3,
        inception_v3.inception_v3_arg_scope,
        "Ens3AdvInceptionV3",
        "ens3_adv_inception_v3_rename.ckpt",
        "Predictions",
    ),
    "ens4_adv_inception_v3": (
        inception_v3.inception_v3,
        inception_v3.inception_v3_arg_scope,
        "Ens4AdvInceptionV3",
        "ens4_adv_inception_v3_rename.ckpt",
        "Predictions",
    ),
    "ens_adv_inception_resnet_v2": (
        inception_resnet_v2.inception_resnet_v2,
        inception_resnet_v2.inception_resnet_v2_arg_scope,
        "EnsAdvInceptionResnetV2",
        "ens_adv_inception_resnet_v2_rename.ckpt",
        "Predictions",
    ),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--model", choices=SPECS, required=True)
    p.add_argument("--batch", type=int, default=5)
    p.add_argument("--defended", action="store_true")
    p.add_argument("--clean-dir")
    a = p.parse_args()
    run = Path(a.run)
    data = Path(a.data)
    rows = sorted(csv.DictReader((data / "val_rs.csv").open()), key=lambda r: r["filename"])
    assert {r["filename"] for r in rows} == {
        p.name for p in (run / "adversarial").iterdir() if p.is_file()
    }, "Missing or extraneous adversarial files"
    fn, scope, varscope, ckpt, key = SPECS[a.model]
    x = tf.placeholder(tf.float32, [None, 299, 299, 3])
    with slim.arg_scope(scope()):
        _, ends = fn(x, num_classes=1001, is_training=False, scope=varscope)
    pred = tf.argmax(ends[key], 1)
    saver = tf.train.Saver(slim.get_model_variables(scope=varscope))
    cfg = tf.ConfigProto()
    cfg.gpu_options.allow_growth = True
    out = []
    with tf.Session(config=cfg) as sess:
        saver.restore(sess, str(ROOT / "assets/models" / ckpt))
        for i in range(0, len(rows), a.batch):
            rr = rows[i : i + a.batch]
            clean_dir = Path(a.clean_dir) if a.clean_dir else data / "val_rs"
            clean = np.stack(
                [np.asarray(Image.open(clean_dir / r["filename"]), dtype=np.float32) for r in rr]
            )
            adv = np.stack(
                [
                    np.asarray(Image.open(run / "adversarial" / r["filename"]), dtype=np.float32)
                    for r in rr
                ]
            )
            assert clean.shape == adv.shape
            # 相同模型分别预测干净图和已保存的对抗PNG，确保结果包含保存量化的影响。
            cp = sess.run(pred, {x: clean / 127.5 - 1})
            ap = sess.run(pred, {x: adv / 127.5 - 1})
            for r, c, b, u, v in zip(rr, cp, ap, clean, adv):
                linf = float(np.max(np.abs(v - u)))
                if not a.defended:
                    assert linf <= 16, "Saved PNG violates epsilon"
                out.append(
                    dict(
                        filename=r["filename"],
                        label=int(r["label"]),
                        clean_pred=int(c),
                        adv_pred=int(b),
                        linf_uint8=linf,
                        l2=float(np.linalg.norm(v - u)),
                    )
                )
    target = run / "metrics"
    target.mkdir(exist_ok=True)
    with (target / (a.model + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    # 条件ASR只保留该目标模型原本分类正确的图；分母为0时记录None而非伪造0%。
    correct = [r for r in out if r["clean_pred"] == r["label"]]
    m = dict(
        model=a.model,
        n=len(out),
        clean_accuracy=sum(r["clean_pred"] == r["label"] for r in out) / len(out),
        asr_all=sum(r["adv_pred"] != r["label"] for r in out) / len(out),
        n_clean_correct=len(correct),
        asr_clean_correct=(
            sum(r["adv_pred"] != r["label"] for r in correct) / len(correct) if correct else None
        ),
        max_linf_uint8=max(r["linf_uint8"] for r in out),
    )
    m.update(
        evaluation_kind="defended" if a.defended else "attack",
        clean_input=str(clean_dir),
        norm_reference=(
            "defended_clean_vs_defended_adv"
            if a.defended and a.clean_dir
            else "original_clean_vs_adv"
        ),
    )
    (target / (a.model + ".json")).write_text(json.dumps(m, indent=2))
    print(json.dumps(m))


if __name__ == "__main__":
    main()
