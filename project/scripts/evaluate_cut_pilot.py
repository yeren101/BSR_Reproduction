# 中文阅读说明：分块策略的小规模先导评测
# 输入/输出：读取少量输入并比较不同切割策略。
# 核对重点：先导结果用于调试，不能替代固定评测集结论。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""CPU evaluation of the fixed five-cat attack pilot; not a paper/full-cohort result."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from PIL import Image
from clean_baseline import ROOT, measure

POLICIES = [
    "random",
    "random_control",
    "subject",
    "features",
    "feature_spread",
    "hybrid_control",
    "hybrid",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT / "validation/cat_attack_v3")
    args = parser.parse_args()
    folder = args.folder.resolve()
    rows = sorted(csv.DictReader((folder / "data/val_rs.csv").open()), key=lambda r: r["filename"])
    n = len(rows)
    labels = np.array([int(r["label"]) for r in rows])
    names = [r["filename"] for r in rows]
    images = []
    configurations = {}
    for policy in ["clean"] + POLICIES:
        where = folder / "data/val_rs" if policy == "clean" else folder / policy / "adversarial"
        if policy != "clean":
            if not (folder / policy / "ATTACK_COMPLETE").is_file():
                raise ValueError("Incomplete attack: " + policy)
            configurations[policy] = json.loads((folder / policy / "config.json").read_text())
        images.extend(np.asarray(Image.open(where / name).convert("RGB")) for name in names)
    images = np.stack(images)
    clean = images[:n].astype("int16")
    records = []
    summary = []
    for model in ["inception_v3", "resnet_v2", "ens3_adv_inception_v3"]:
        predictions = np.asarray(measure(model, images, batch=5, threads=4)).reshape(
            1 + len(POLICIES), n
        )
        correct = predictions[0] == labels
        for index, policy in enumerate(POLICIES, 1):
            linfs = np.max(
                np.abs(images[index * n : (index + 1) * n].astype("int16") - clean), axis=(1, 2, 3)
            )
            assert linfs.max() <= 16
            for i, name in enumerate(names):
                records.append(
                    dict(
                        model=model,
                        policy=policy,
                        filename=name,
                        label=int(labels[i]),
                        clean_pred=int(predictions[0, i]),
                        adv_pred=int(predictions[index, i]),
                        linf_uint8=int(linfs[i]),
                    )
                )
            summary.append(
                dict(
                    model=model,
                    policy=policy,
                    n=n,
                    clean_correct=int(correct.sum()),
                    adv_wrong=int((predictions[index] != labels).sum()),
                    asr_pct=float(100 * np.mean(predictions[index] != labels)),
                    max_linf_uint8=int(linfs.max()),
                )
            )
    for filename, content in [("predictions.csv", records), ("summary.csv", summary)]:
        with (folder / filename).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(content[0]))
            writer.writeheader()
            writer.writerows(content)
    (folder / "pilot_protocol.json").write_text(
        json.dumps(
            dict(
                n=n,
                source="inception_v3",
                models=["inception_v3", "resnet_v2", "ens3_adv_inception_v3"],
                policies=POLICIES,
                configs=configurations,
                landmarks_used_by_attack=False,
                paper_formal=False,
                note="small selected cat cohort; no significance or general improvement claim",
            ),
            indent=2,
        )
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
