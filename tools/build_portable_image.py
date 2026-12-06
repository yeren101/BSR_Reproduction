# 中文阅读说明：可加载Docker归档构建
# 输入/输出：核对基础镜像digest和每层diff_id，添加应用层并写出Docker manifest。
# 核对重点：未执行的RUN不会假称已完成，深度学习环境仍在容器运行时准备。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Assemble a real docker-load archive from a pinned registry image without a daemon.

All upstream compressed digests and uncompressed diff_ids are checked. No RUN
commands are pretended to have executed. Runtime env setup is explicit in notebooks.
"""
import concurrent.futures, copy, datetime, gzip, hashlib, io, json, os, shutil, sys, tarfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT.parent / ".container_cache"
CACHE.mkdir(exist_ok=True)
REPO = "jupyter/base-notebook"
DIGEST = "sha256:6bf7e6e661508753977143021abddfbe3bd36229641543c9b029cd00dd4e7e0c"
TAG = "bsr-notebook:2026-12-06-commented"


# 逐块计算SHA256，避免为校验而把整个大文件一次读入内存。
def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    token = json.load(
        urllib.request.urlopen(
            "https://auth.docker.io/token?service=registry.docker.io&scope=repository:"
            + REPO
            + ":pull",
            timeout=40,
        )
    )["token"]

    def request(path):
        return urllib.request.Request(
            "https://registry-1.docker.io/v2/" + REPO + "/" + path,
            headers={
                "Authorization": "Bearer " + token,
                "Accept": "application/vnd.docker.distribution.manifest.v2+json,application/vnd.oci.image.manifest.v1+json",
            },
        )

    raw = urllib.request.urlopen(request("manifests/" + DIGEST), timeout=60).read()
    assert hashlib.sha256(raw).hexdigest() == DIGEST.split(":")[1]
    manifest = json.loads(raw)
    config_raw = urllib.request.urlopen(
        request("blobs/" + manifest["config"]["digest"]), timeout=60
    ).read()
    assert hashlib.sha256(config_raw).hexdigest() == manifest["config"]["digest"].split(":")[1]
    config = json.loads(config_raw)

    def layer(pair):
        i, item = pair
        digest = item["digest"].split(":")[1]
        compressed = CACHE / (digest + ".gz")
        target = CACHE / (digest + ".tar")
        if not compressed.exists() or sha(compressed) != digest:
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(
                        request("blobs/" + item["digest"]), timeout=90
                    ) as r, compressed.open("wb") as out:
                        shutil.copyfileobj(r, out, 1024 * 1024)
                    assert sha(compressed) == digest
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(attempt + 1)
        expected = config["rootfs"]["diff_ids"][i].split(":")[1]
        if not target.exists() or sha(target) != expected:
            with gzip.open(compressed, "rb") as src, target.open("wb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
        assert sha(target) == expected
        print("Verified base layer", i + 1, "/", len(manifest["layers"]), flush=True)
        return target

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        layers = list(pool.map(layer, enumerate(manifest["layers"])))
    if "--base-only" in sys.argv:
        return
    app = CACHE / "bsr_notebook_app.tar"
    files = []
    with tarfile.open(app, "w", format=tarfile.PAX_FORMAT) as tar:
        for name in [
            "opt/bsr",
            "opt/bsr/project",
            "opt/bsr/notebooks",
            "opt/bsr/container",
            "home/jovyan/work/bsr",
        ]:
            info = tarfile.TarInfo(name)
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            info.uid = 1000
            info.gid = 100
            tar.addfile(info)
        for folder in ["project", "notebooks", "container"]:
            for p in sorted((ROOT / folder).rglob("*")):
                if not p.is_file() or "__pycache__" in p.parts:
                    continue
                name = "opt/bsr/" + p.relative_to(ROOT).as_posix()
                info = tar.gettarinfo(str(p), arcname=name)
                info.uid = 1000
                info.gid = 100
                info.uname = "jovyan"
                info.gname = "users"
                info.mode = 0o755 if p.suffix == ".sh" else 0o644
                with p.open("rb") as f:
                    tar.addfile(info, f)
                files.append(dict(path=name, bytes=p.stat().st_size, sha256=sha(p)))
    created = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    result = copy.deepcopy(config)
    result["created"] = created
    result["rootfs"]["diff_ids"].append("sha256:" + sha(app))
    result.setdefault("history", []).append(
        dict(
            created=created,
            created_by="Add annotated BSR notebooks and explicit environment/download scripts; no weights",
        )
    )
    cfg = result["config"]
    cfg["User"] = "1000"
    cfg["WorkingDir"] = "/opt/bsr"
    cfg["Entrypoint"] = ["tini", "-g", "--", "/bin/bash", "/opt/bsr/container/entrypoint.sh"]
    cfg["Cmd"] = ["lab"]
    values = dict(x.split("=", 1) for x in cfg["Env"])
    values.update(
        BSR_PROJECT="/opt/bsr/project",
        BSR_WORKSPACE="/home/jovyan/work/bsr",
        CONDA_ENVS_PATH="/home/jovyan/work/bsr/envs",
        NVIDIA_VISIBLE_DEVICES="all",
        NVIDIA_DRIVER_CAPABILITIES="compute,utility",
        PYTHONDONTWRITEBYTECODE="1",
    )
    cfg["Env"] = [k + "=" + v for k, v in values.items()]
    cfg.setdefault("Labels", {}).update(
        {
            "org.opencontainers.image.title": "BSR annotated Notebook reproduction",
            "org.opencontainers.image.source": "https://github.com/Trustworthy-AI-Group/BSR",
            "bsr.weights.embedded": "false",
            "bsr.envs.preinstalled": "jupyter only; core/defense/paired explicitly bootstrapped",
        }
    )
    data = json.dumps(result, separators=(",", ":")).encode()
    config_name = hashlib.sha256(data).hexdigest() + ".json"
    all_layers = layers + [app]
    layer_names = [sha(p) + "/layer.tar" for p in all_layers]
    docker_manifest = [dict(Config=config_name, RepoTags=[TAG], Layers=layer_names)]
    out = ROOT / "dist" / "commented_20261206"
    out.mkdir(exist_ok=True)
    image = out / "bsr-notebook-2026-12-06-commented.docker.tar.gz"
    with tarfile.open(image, "w:gz", compresslevel=6, format=tarfile.PAX_FORMAT) as tar:
        for name, payload in [
            (config_name, data),
            ("manifest.json", json.dumps(docker_manifest).encode()),
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
        for p, name in zip(all_layers, layer_names):
            tar.add(p, arcname=name, recursive=False)
    image.with_suffix(image.suffix + ".sha256").write_text(
        sha(image) + "  " + image.name + "\n", newline="\n"
    )
    report = dict(
        base=REPO + "@" + DIGEST,
        platform="linux/amd64",
        tag=TAG,
        image_id="sha256:" + config_name[:-5],
        archive_bytes=image.stat().st_size,
        archive_sha256=sha(image),
        application_files=files,
        base_compressed_digest_checks="pass",
        base_diff_id_checks="pass",
        models_embedded=False,
        docker_runtime_test="not performed; no local daemon",
        GPU_test="not performed",
    )
    (out / "IMAGE_PROVENANCE.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8", newline="\n"
    )
    print("DOCKER_ARCHIVE_READY", image, image.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
