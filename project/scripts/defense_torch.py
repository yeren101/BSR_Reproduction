# 中文阅读说明：PyTorch学习式防御
# 输入/输出：加载HGD或随机平滑等模型，返回干净与对抗输入的预测。
# 核对重点：独立环境避免升级TF旧依赖，RS弃权不能悄悄忽略。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Adapters for author HGD/NRP/RS. Each process loads one defense family.

The identity of a defense is verified against its author repository; that does
not establish that BSR Table 4 used exactly the same variant or classifier.
"""
import argparse, csv, importlib.util, json, random, sys, time, types
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TVF

ROOT = Path(__file__).resolve().parents[1]


def module(name, path, replace=None, extra=None):
    source = Path(path).read_text(encoding="utf-8")
    for old, new in (replace or {}).items():
        source = source.replace(old, new)
    m = types.ModuleType(name)
    m.__file__ = str(path)
    m.__dict__.update(extra or {})
    sys.modules[name] = m
    exec(compile(source, str(path), "exec"), m.__dict__)
    return m


def tensor(path, device):
    return TVF.to_tensor(Image.open(path).convert("RGB")).unsqueeze(0).to(device)


def hgd(device):
    folder = ROOT / "runtime/defenses/hgd"
    assert folder.exists(), "Run scripts/prepare_defenses.py first"
    sys.path.insert(0, str(folder))
    models = []
    for py, ckpt, norm in [
        ("res152_wide", "denoise_res_015.ckpt", "torch"),
        ("inres", "denoise_inres_014.ckpt", "tf"),
        ("v3", "denoise_incepv3_012.ckpt", "tf"),
        ("resnext101", "denoise_rex_001.ckpt", "torch"),
    ]:
        provider = __import__(py)
        _, model = provider.get_model()
        state = torch.load(
            ROOT / "assets/defenses/hgd" / ckpt, map_location="cpu", weights_only=False
        )
        model.load_state_dict(state.get("state_dict", state))
        models.append((model.to(device).eval().net, norm))
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    def predict(x):
        outputs = [
            net((x - mean) / std if norm == "torch" else (x - 0.5) / 0.5, True)[-1]
            for net, norm in models
        ]
        return int(torch.stack(outputs).sum(0).argmax(1).item()) + 1

    return predict


def rs(device, sigma, n, alpha, batch):
    folder = ROOT / "vendor/smoothing/code"
    sys.path.insert(0, str(folder))
    module("datasets", folder / "datasets.py", {".cuda()": ".to(device)"}, {"device": device})
    arch = module(
        "architectures", folder / "architectures.py", {".cuda()": ".to(device)"}, {"device": device}
    )
    core = module("smoothing_core", folder / "core.py", {"device='cuda'": "device=x.device"})
    checkpoint = torch.load(
        ROOT / "assets/defenses/rs/checkpoint_sigma0.50.pth.tar",
        map_location="cpu",
        weights_only=False,
    )
    model = arch.get_architecture(checkpoint["arch"], "imagenet")
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    smoother = core.Smooth(model, 1000, sigma)

    def predict(x):
        # Official ImageNet test preprocessing: shorter edge256, center crop224.
        pixels = np.rint(x.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        im = TVF.to_tensor(
            TVF.center_crop(TVF.resize(Image.fromarray(pixels), 256), [224, 224])
        ).to(device)
        p = int(smoother.predict(im, n, alpha, batch))
        return p + 1 if p >= 0 else -1

    return predict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--defense", choices=["HGD", "NRP", "RS"], required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--labels")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--noise-batch", type=int, default=32)
    p.add_argument("--alpha", type=float, default=0.001)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    device = torch.device(a.device)
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    files = sorted(Path(a.input).glob("*.png"))
    files = files[: a.limit] if a.limit else files
    assert files
    config = vars(a).copy()
    config.update(
        protocol_status="author_defense_recipe; BSR Table4 exact variant/classifier not independently confirmed",
        torch=torch.__version__,
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    start = time.perf_counter()
    if a.defense == "NRP":
        sys.path.insert(0, str(ROOT / "vendor/NRP"))
        from networks import NRP

        model = NRP(3, 3, 64, 23)
        model.load_state_dict(
            torch.load(ROOT / "assets/defenses/nrp/NRP.pth", map_location="cpu", weights_only=False)
        )
        model.to(device).eval()
        images = out / "images"
        images.mkdir()
        with torch.no_grad():
            for f in files:
                x = tensor(f, device)
                if a.dynamic:
                    original = x
                    x = original + torch.randn_like(original) * 0.05
                    x = torch.minimum(
                        torch.maximum(x, original - 16 / 255), original + 16 / 255
                    ).clamp(0, 1)
                y = model(x).clamp(0, 1)
                pixels = np.rint(y.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                Image.fromarray(pixels).save(images / f.name)
                print("purified", f.name, flush=True)
    else:
        assert a.labels, "HGD/RS require --labels"
        labels = {r["filename"]: int(r["label"]) for r in csv.DictReader(open(a.labels))}
        predict = (
            hgd(device)
            if a.defense == "HGD"
            else rs(device, 0.5, a.samples, a.alpha, a.noise_batch)
        )
        rows = []
        with torch.no_grad():
            for f in files:
                prediction = predict(tensor(f, device))
                rows.append(
                    dict(
                        filename=f.name,
                        label=labels[f.name],
                        prediction=prediction,
                        abstained=prediction == -1,
                    )
                )
                print(f.name, prediction, flush=True)
        with (out / "predictions.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        accepted = [r for r in rows if not r["abstained"]]
        metrics = dict(
            n=len(rows),
            accuracy=sum(r["prediction"] == r["label"] for r in rows) / len(rows),
            misclassification_including_abstention=sum(r["prediction"] != r["label"] for r in rows)
            / len(rows),
            abstention_rate=sum(r["abstained"] for r in rows) / len(rows),
            misclassification_given_nonabstention=(
                sum(r["prediction"] != r["label"] for r in accepted) / len(accepted)
                if accepted
                else None
            ),
        )
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "seconds.txt").write_text(str(time.perf_counter() - start))
    (out / "COMPLETE").touch()


if __name__ == "__main__":
    main()
