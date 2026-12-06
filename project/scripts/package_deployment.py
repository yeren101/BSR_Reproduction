# 中文阅读说明：部署包生成
# 输入/输出：按代码、数据和防御资源的边界建立ZIP与校验清单。
# 核对重点：输出可传输部署材料，不执行远程服务器命令。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Two deployment archives: small code bundle plus immutable canonical assets."""
import argparse, hashlib, json, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# 逐块计算SHA256，避免为校验而把整个大文件一次读入内存。
def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["all", "code", "assets", "defenses"], default="all")
    args = parser.parse_args()
    out = ROOT.parent / "BSR_deployment"
    out.mkdir(exist_ok=True)
    summaries = (
        json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else []
    )
    for name, kind in [
        ("BSR_code.zip", "code"),
        ("BSR_assets.zip", "assets"),
        ("BSR_defense_assets.zip", "defenses"),
    ]:
        if args.only != "all" and args.only != kind:
            continue
        is_assets = kind != "code"
        files = []
        for p in ROOT.rglob("*"):
            rel = p.relative_to(ROOT)
            if (
                not p.is_file()
                or any(
                    x in {"downloads", "exports", "__pycache__", ".git", ".ipynb_checkpoints"}
                    for x in rel.parts
                )
                or p.name.endswith((".part", ".partial"))
            ):
                continue
            if rel.parts[:2] == ("assets", "defenses") and p.name.endswith((".zip", ".tar.gz")):
                continue
            file_kind = (
                "defenses"
                if rel.parts[:2] == ("assets", "defenses")
                else "assets" if rel.parts[0] == "assets" else "code"
            )
            if file_kind == kind:
                files.append(p)
        path = out / name
        manifest = []
        compression = zipfile.ZIP_STORED if is_assets else zipfile.ZIP_DEFLATED
        with zipfile.ZipFile(
            path,
            "w",
            compression=compression,
            compresslevel=None if is_assets else 1,
            allowZip64=True,
        ) as z:
            for p in files:
                arc = "BSR_reproduction/" + p.relative_to(ROOT).as_posix()
                z.write(p, arc)
                manifest.append(dict(path=arc, bytes=p.stat().st_size, sha256=sha(p)))
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
        (out / (name + ".manifest.json")).write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        summaries = [r for r in summaries if r["archive"] != name] + [
            dict(archive=name, bytes=path.stat().st_size, files=len(files), sha256=sha(path))
        ]
        print(name, path.stat().st_size, "bytes;", len(files), "files", flush=True)
    (out / "SHA256SUMS").write_text(
        "\n".join(r["sha256"] + "  " + r["archive"] for r in summaries) + "\n"
    )
    (out / "summary.json").write_text(json.dumps(summaries, indent=2))
    print(
        "Extract code + core assets + defense assets into the same parent directory. Existing core assets do not need reuploading. Download/archive caches are omitted when extracted weights are present."
    )


if __name__ == "__main__":
    main()
