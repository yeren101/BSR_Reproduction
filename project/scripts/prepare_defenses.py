# 中文阅读说明：第三方防御代码的兼容整理
# 输入/输出：准备防御入口、依赖适配及运行目录。
# 核对重点：代码已准备不等于权重齐备或防御ASR已完成。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Generate visible TF1/Python2 compatibility ports; pristine vendor files remain unchanged."""
import ast, difflib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write(src, out, transform):
    text = src.read_text(encoding="utf-8")
    patched = transform(text)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(patched, encoding="utf-8")
    out.with_suffix(out.suffix + ".diff").write_text(
        "".join(
            difflib.unified_diff(
                text.splitlines(True),
                patched.splitlines(True),
                fromfile=str(src.relative_to(ROOT)),
                tofile=str(out.relative_to(ROOT)),
            )
        ),
        encoding="utf-8",
    )
    ast.parse(patched)


def tfport(s):
    s = s.replace(
        "import tensorflow as tf", "import tensorflow.compat.v1 as tf\ntf.disable_v2_behavior()"
    ).replace("slim = tf.contrib.slim", "import tf_slim as slim")
    s = s.replace("from scipy.misc import imread", "from imageio import imread").replace(
        "imread(f, mode='RGB')", "imread(f, pilmode='RGB')"
    )
    s = (
        s.replace(
            "from tensorflow.contrib.slim.nets import inception", "from nets import inception"
        )
        .replace(
            "from tensorflow.contrib.slim.nets import vgg, resnet_v2, resnet_utils",
            "from nets import vgg, resnet_v2, resnet_utils",
        )
        .replace(
            "from tensorflow.contrib.layers.python.layers import layers as layers_lib",
            "import tf_slim as layers_lib",
        )
    )
    return s


def main():
    for src in (ROOT / "vendor/Guided-Denoise/nips_deploy").rglob("*.py"):
        write(
            src,
            ROOT
            / "runtime/defenses/hgd"
            / src.relative_to(ROOT / "vendor/Guided-Denoise/nips_deploy"),
            lambda s: s.expandtabs(8),
        )
    write(
        ROOT / "vendor/Randomization/inception_resnet_v2.py",
        ROOT / "runtime/defenses/randomization/inception_resnet_v2.py",
        tfport,
    )
    write(ROOT / "upstream/nets/vgg.py", ROOT / "runtime/defenses/nips_r3/vgg.py", tfport)
    for name in ["defense_mmd.py", "inception_resnet_v2.py"]:

        def port(s):
            s = tfport(s)
            if name == "defense_mmd.py":
                s = s.replace(
                    "from nets import inception", "from nets import inception_v3 as inception"
                ).replace(
                    "from nets import vgg, resnet_v2, resnet_utils",
                    "import vgg\nfrom nets import resnet_v2, resnet_utils",
                )
                s = s.replace(
                    "from PIL import Image", "from PIL import Image\nfrom io import BytesIO"
                )
                s = s.replace(
                    "im.save('/dev/shm/tmp.jpg', quality=50)\n  transcoded = Image.open('/dev/shm/tmp.jpg')",
                    "buffer = BytesIO()\n  im.save(buffer, format='JPEG', quality=50)\n  buffer.seek(0)\n  transcoded = Image.open(buffer)",
                )
                s = s.replace("tf.gfile.Open(filepath)", "tf.gfile.Open(filepath, 'rb')")
                s = s.replace(
                    "tf.squeeze(result[0])[:, 1:]",
                    "tf.reshape(result[0], [-1, self.num_classes])[:, 1:]",
                )
                # Models are generated under original scopes by prepare_nips_weights.py.
                for filename in [
                    "ens_adv_inception_resnet_v2.ckpt",
                    "adv_inception_v3.ckpt",
                    "resnet_v2_152.ckpt",
                    "vgg_16.ckpt",
                ]:
                    s = s.replace(
                        "'" + filename + "'",
                        "os.path.join(FLAGS.checkpoint_path, '" + filename + "')",
                    )
            return s

        write(ROOT / "vendor/nips-2017/mmd" / name, ROOT / "runtime/defenses/nips_r3" / name, port)

    # FD has a skipped first image and non-integer split count in Python3.
    # Fix these mechanical defects only. 299x299 border handling remains blocked.
    def fdport(s):
        return (
            s.expandtabs(8)
            .replace("w / num", "w // num")
            .replace("h / num", "h // num")
            .replace("range(1, n)", "range(0, n)")
        )

    write(
        ROOT / "vendor/FD/utils/feature_distillation.py",
        ROOT / "runtime/defenses/fd/feature_distillation.py",
        fdport,
    )
    print("Prepared HGD, R&P, NIPS-r3 and FD compatibility ports and diffs")


if __name__ == "__main__":
    main()
