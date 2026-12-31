"""Pack synchronized playback proxies into the HTML. Never use them for scoring."""

import base64
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

from data import load, write
from experiment import ROOT, digest, plan

CACHE = ROOT / "portable"
MANIFEST = ROOT / "previews.json"
WIDTH, HEIGHT, FPS, HZ = 640, 360, 25, 44100
KEYS = {j["id"]: j for j in plan() if {"panel", "deep"}.intersection(j["purposes"])}
PATTERN = re.compile(
    r'<script type="application/octet-stream" id="clip-(\w+)">([A-Za-z0-9+/=\n]+)</script>'
)


def encode(job):
    import imageio_ffmpeg

    key = job["id"]
    source = ROOT / "native" / (key + ".mp4")
    target = CACHE / source.name
    meta = CACHE / (key + ".json")
    sha = digest(source.read_bytes())
    assert sha == load(ROOT / "raw" / meta.name)["streams"]["sha256"]
    if meta.exists() and target.exists():
        row = load(meta)
        if row["native_sha256"] == sha and row["sha256"] == digest(target.read_bytes()):
            return row
    tmp = target.with_suffix(".partial.mp4")
    vf = f"scale={WIDTH}:{HEIGHT}:flags=lanczos,setsar=1,fps={FPS},tpad=stop_mode=clone:stop_duration=0.32"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-threads",
            "2",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-map_metadata",
            "-1",
            "-vf",
            vf,
            "-af",
            f"aresample={HZ},apad",
            "-t",
            str(job["seconds"]),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "slow",
            "-crf",
            "23",
            "-maxrate",
            "435k",
            "-bufsize",
            "500k",
            "-threads",
            "3",
            "-c:a",
            "aac",
            "-ac",
            "2",
            "-ar",
            str(HZ),
            "-b:a",
            "96k",
            "-movflags",
            "+faststart",
            str(tmp),
        ],
        check=True,
    )
    tmp.replace(target)
    info = {"native_sha256": sha, "sha256": digest(target.read_bytes()), "bytes": target.stat().st_size}
    write(meta, info)
    return info


def extract(html):
    return {key: base64.b64decode(text) for key, text in PATTERN.findall(html)}


def encoded(payload):
    return "\n".join(
        f'<script type="application/octet-stream" id="clip-{key}">'
        + base64.b64encode(buf).decode("ascii")
        + "</script>"
        for key, buf in payload.items()
    )


def clips(quality):
    """A checkout with no local media can rebuild from the shipped HTML."""
    meta = load(MANIFEST)
    assert set(meta) == set(KEYS)
    result = {}
    existing = None
    for key in KEYS:
        target = CACHE / (key + ".mp4")
        if target.exists():
            buf = target.read_bytes()
        else:
            if existing is None:
                existing = extract((ROOT / "index.html").read_text())
            buf = existing[key]
        assert quality[key]["sha256"] == meta[key]["native_sha256"]
        assert digest(buf) == meta[key]["sha256"] and len(buf) == meta[key]["bytes"]
        result[key] = buf
    return result


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    present = [j for key, j in KEYS.items() if (ROOT / "native" / (key + ".mp4")).exists()]
    with ThreadPoolExecutor(max_workers=3) as pool:
        manifest = {j["id"]: row for j, row in zip(present, pool.map(encode, present))}
    print(len(manifest), "clips;", sum(row["bytes"] for row in manifest.values()), "bytes")
    if len(manifest) == len(KEYS):
        write(MANIFEST, manifest)
