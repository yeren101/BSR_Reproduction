# 中文阅读说明：本地准备配对环境的Linux依赖
# 输入/输出：解析并下载目标Python/Linux平台对应的wheel。
# 核对重点：不能把Windows安装目录直接复制到Linux当成可用环境。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Resolve Linux files, reuse old verified wheels, build only pure-Python sdists."""
import concurrent.futures, html.parser, importlib.util, json, os, shutil, subprocess, tarfile, urllib.parse, urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT.parent / "BSR_deployment"
OUT = DEPLOY / "BSR_offline_paired"
spec = importlib.util.spec_from_file_location(
    "tf_download", ROOT / "scripts/prepare_offline_tf25.py"
)
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
d.OUT = OUT
platforms = ["manylinux_2_%d_x86_64" % n for n in range(35, 4, -1)] + [
    "manylinux2014_x86_64",
    "manylinux2010_x86_64",
    "manylinux1_x86_64",
    "linux_x86_64",
]
tags = list(d.cpython_tags((3, 10), ["cp310"], platforms)) + list(
    d.compatible_tags((3, 10), "cp310", platforms)
)
rank = {t: i for i, t in reversed(list(enumerate(tags)))}


class Links(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.extend(v for k, v in attrs if k == "href")


def fetch(requirement):
    name, version = requirement.split("==")
    entries = []
    if "+cu121" in version:
        url = "https://download.pytorch.org/whl/cu121/" + name + "/"
        parser = Links()
        parser.feed(urllib.request.urlopen(url, timeout=60).read().decode())
        for link in parser.links:
            u = urllib.parse.urljoin(url, link)
            filename = urllib.parse.unquote(urllib.parse.urlparse(u).path.rsplit("/", 1)[-1])
            try:
                _, v, _, ts = d.parse_wheel_filename(filename)
                if str(v) != version:
                    continue
                matched = [rank[t] for t in ts if t in rank]
                if matched:
                    entries.append(
                        (
                            min(matched),
                            dict(
                                filename=filename,
                                url=u.split("#")[0],
                                digests={
                                    "sha256": urllib.parse.parse_qs(
                                        urllib.parse.urlparse(u).fragment
                                    )["sha256"][0]
                                },
                                packagetype="bdist_wheel",
                            ),
                        )
                    )
            except Exception:
                continue
        entry = min(entries, key=lambda x: x[0])[1]
        with urllib.request.urlopen(
            urllib.request.Request(entry["url"], method="HEAD"), timeout=60
        ) as r:
            entry["size"] = int(r.headers["Content-Length"])
    else:
        meta = json.load(
            urllib.request.urlopen(
                "https://pypi.org/pypi/" + name + "/" + version + "/json", timeout=60
            )
        )
        for e in meta["urls"]:
            if e["filename"].endswith(".whl") and not e.get("yanked"):
                matched = [rank[t] for t in d.parse_wheel_filename(e["filename"])[3] if t in rank]
                if matched:
                    entries.append((min(matched), e))
        entry = (
            min(entries, key=lambda x: x[0])[1]
            if entries
            else next(e for e in meta["urls"] if e["packagetype"] == "sdist")
        )
    filename = entry["filename"]
    expected = entry["digests"]["sha256"]
    path = OUT / "packages" / filename
    reused = None
    for old in ["BSR_offline_defenses", "BSR_offline_tf25"]:
        candidate = DEPLOY / old / "packages" / filename
        if candidate.exists() and d.sha(candidate) == expected:
            if not path.exists():
                os.link(candidate, path)
            reused = old + "/packages/" + filename
            break
    if not path.exists() or d.sha(path) != expected:
        part = path.with_suffix(path.suffix + ".partial")
        if entry["size"] > 64 * 1024 * 1024:
            d.download_large(entry, part)
        else:
            with urllib.request.urlopen(entry["url"], timeout=90) as r:
                part.write_bytes(r.read())
        if d.sha(part) != expected:
            raise ValueError("SHA mismatch " + filename)
        part.replace(path)
    provenance = None
    if entry["packagetype"] == "sdist":
        src = OUT / "build_sources" / name
        src.mkdir(parents=True, exist_ok=True)
        with tarfile.open(path) as t:
            t.extractall(src, filter="data")
        project = next(p for p in src.iterdir() if p.is_dir())
        build = OUT / "built_wheels"
        build.mkdir(exist_ok=True)
        subprocess.run(
            [
                str(ROOT.parent / ".tools/paired-build/Scripts/python.exe"),
                "-m",
                "build",
                "--wheel",
                "--no-isolation",
                "--outdir",
                str(build.resolve()),
                str(project.resolve()),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        wheel = next(
            p
            for p in build.glob("*.whl")
            if d.canonicalize_name(d.parse_wheel_filename(p.name)[0]) == d.canonicalize_name(name)
        )
        if not wheel.name.endswith("-none-any.whl"):
            raise ValueError("Only platform-independent local builds allowed")
        provenance = dict(
            source_filename=path.name,
            source_sha256=expected,
            source_url=entry["url"],
            build="Windows CPython3.10; pure Python none-any wheel",
        )
        path = OUT / "packages" / wheel.name
        shutil.copy2(wheel, path)
        expected = d.sha(path)
        reused = None
    print("Verified pip", path.name, "REUSE" if reused else "NEW", flush=True)
    return dict(
        requirement=requirement,
        filename=path.name,
        sha256=expected,
        bytes=path.stat().st_size,
        url=entry["url"],
        kind="bdist_wheel",
        reuse=reused,
        build=provenance,
    )


def main():
    (OUT / "packages").mkdir(parents=True, exist_ok=True)
    requirements = (
        DEPLOY / "requirements-paired-linux-py310.txt"
    ).read_text() + "\nsetuptools==75.3.0\nwheel==0.45.1\n"
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(fetch, [s.strip() for s in requirements.splitlines() if "==" in s]))
    # Verify dependency metadata in every selected wheel for Linux CPython3.10.
    checker = (ROOT / "scripts/prepare_offline_tf25.py").read_text()
    checker = (
        checker[checker.index("def verify_dependencies(rows):") : checker.index("\ndef main():")]
        .replace("3.8.18", "3.10.22")
        .replace("3.8", "3.10")
    )
    namespace = dict(d.__dict__)
    namespace["OUT"] = OUT
    exec(checker, namespace)
    namespace["verify_dependencies"](rows)
    (OUT / "requirements.txt").write_text(requirements, newline="\n")
    (OUT / "MANIFEST.json").write_text(
        json.dumps(dict(target="Linux CPython3.10 glibc2.35 CUDA12.1", files=rows), indent=2)
    )
    print(
        "PIP_READY",
        len(rows),
        "reuse_bytes",
        sum(r["bytes"] for r in rows if r["reuse"]),
        "new_bytes",
        sum(r["bytes"] for r in rows if not r["reuse"]),
        flush=True,
    )


if __name__ == "__main__":
    main()
