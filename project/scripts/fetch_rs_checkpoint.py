# 中文阅读说明：随机平滑模型权重提取
# 输入/输出：从远程归档读取需要的RS检查点。
# 核对重点：避免把整个大归档复制多份，仍需检查目标文件是否完整。
# 总体阅读顺序见项目根目录《代码阅读指南.txt》。

"""Read the official uncompressed tar index over HTTP ranges; fetch only ImageNet sigma=0.50."""
import concurrent.futures, io, json, tarfile, time
from pathlib import Path
import requests
from fetch_defense_assets import ROOT, sha

URL = "https://drive.usercontent.google.com/download?id=1h_TpbXm5haY5f-l4--IKylmdz6tvPoR4&export=download&confirm=t"


class RemoteTar(io.RawIOBase):
    def __init__(self):
        self.pos = 0
        self.cache = {}
        r = requests.get(URL, headers={"Range": "bytes=0-0"}, timeout=(15, 60))
        r.raise_for_status()
        self.size = int(r.headers["Content-Range"].split("/")[-1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0 if whence == 0 else self.pos if whence == 1 else self.size) + offset
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if self.pos >= self.size:
            return b""
        lo = self.pos
        hi = min(self.size, lo + n) - 1
        key = (lo, hi)
        if key not in self.cache:
            r = requests.get(URL, headers={"Range": "bytes=%d-%d" % key}, timeout=(15, 60))
            r.raise_for_status()
            assert r.status_code == 206
            self.cache[key] = r.content
        content = self.cache[key]
        self.pos += len(content)
        return content


def main():
    remote = RemoteTar()
    with tarfile.open(fileobj=remote, mode="r:") as tar:
        members = tar.getmembers()
        candidate = [
            m
            for m in members
            if m.isfile()
            and "imagenet" in m.name
            and "resnet50" in m.name
            and "noise_0.50" in m.name
            and m.name.endswith("checkpoint.pth.tar")
        ]
        assert len(candidate) == 1, [m.name for m in members]
        member = candidate[0]
    out = ROOT / "assets/defenses/rs/checkpoint_sigma0.50.pth.tar"
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "official_archive_members.json").write_text(
        json.dumps([dict(name=m.name, size=m.size) for m in members], indent=2)
    )
    if out.exists():
        assert out.stat().st_size == member.size
        return
    step = 8 * 1024 * 1024
    parts = out.parent / "segments"
    parts.mkdir(exist_ok=True)
    ranges = [(lo, min(lo + step, member.size) - 1) for lo in range(0, member.size, step)]

    def get(bounds):
        lo, hi = bounds
        p = parts / str(lo)
        if p.exists() and p.stat().st_size == hi - lo + 1:
            return
        for attempt in range(5):
            try:
                start, end = member.offset_data + lo, member.offset_data + hi
                r = requests.get(
                    URL, headers={"Range": "bytes=%d-%d" % (start, end)}, timeout=(15, 90)
                )
                r.raise_for_status()
                assert r.headers["Content-Range"] == "bytes %d-%d/%d" % (start, end, remote.size)
                assert len(r.content) == hi - lo + 1
                p.write_bytes(r.content)
                return
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(attempt + 1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(get, ranges))
    with out.open("wb") as f:
        for lo, _ in ranges:
            f.write((parts / str(lo)).read_bytes())
    assert out.stat().st_size == member.size
    (out.parent / "SOURCE.json").write_text(
        json.dumps(
            dict(
                source="https://github.com/locuslab/smoothing",
                archive_url=URL,
                member=member.name,
                offset=member.offset_data,
                bytes=member.size,
                sha256=sha(out),
                selection="sigma 0.50 matches TransferAttack authors defense script; BSR Table4 exact sigma not disclosed",
            ),
            indent=2,
        )
    )
    for p in parts.iterdir():
        p.unlink()
    parts.rmdir()
    print("Downloaded official RS checkpoint", out, member.size, flush=True)


if __name__ == "__main__":
    main()
