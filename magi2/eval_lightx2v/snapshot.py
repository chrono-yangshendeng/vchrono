"""One share-side archive per snapshot. Exclude active sessions and all model files."""

import argparse
import io
import json
import re
import socket
import tarfile
from pathlib import Path

from experiment import BF16, FP8, LIGHT, OUT, WORK, digest


def redact(content):
    # Keep tracebacks, messages, stack locations, ranks and shapes; omit machine identity.
    for src, name in [
        (BF16, "BF16"),
        (FP8, "FP8"),
        (LIGHT, "LIGHTX"),
        (OUT, "OUT"),
        (WORK, "WORK"),
        (Path.home(), "HOME"),
    ]:
        if len(str(src)) > 2:
            content = content.replace(str(src), "${" + name + "}")
    content = content.replace(socket.gethostname(), "<node>")
    content = re.sub(
        r"/tmp/[^/\s]+/(?:sg|rba|vllm_omni|cpython-[^/]+)/", "${PYTHON}/", content
    )
    content = re.sub(
        r"/(?:opt|usr/local|tmp)/[^ \n\"')]*?/site-packages/", "${SITE}/", content
    )
    content = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b", "<addr>", content)
    content = re.sub(r"(?im)(^\s*host\s*:\s*)\S+", r"\1<node>", content)
    return content


def snapshot(name, tags, include, skip):
    assert re.fullmatch(r"[a-z0-9_-]+", name)
    dest = OUT / "transfer" / (name + ".tar")
    dest.parent.mkdir(exist_ok=True)
    assert not dest.exists()
    files = set()
    sessions = set()
    for run in (OUT / "runs").glob("*.json"):
        record = json.loads(run.read_text())
        if (
            not record.get("idle_after")
            or (tags and record["group"] not in tags)
            or run.stem in skip
        ):
            continue
        sessions.add(run.stem)
        files.add(run)
        files.add(OUT / "traces" / (run.stem + ".csv.gz"))
        files.add(OUT / "logs" / (run.stem + ".log"))
        for key in ("tests", "config"):
            files.update((OUT / key).glob(run.stem + "*.json"))
    for item in (OUT / "raw").glob("*.json"):
        meta = json.loads(item.read_text())
        if meta["run"] not in sessions:
            continue
        files.add(item)
        if include and meta["role"] not in ("warmup", "repeat", "prime"):
            path = OUT / "native" / (item.stem + ".mp4")
            assert digest(path) == meta["streams"]["sha256"]
            files.add(path)
    files.update(
        OUT / key
        for key in ("machine.json", "bf16.json", "fp8.json")
        if (OUT / key).exists()
    )
    print("sessions", sorted(sessions), flush=True)
    with tarfile.open(dest.with_suffix(".partial"), "x") as output:
        for path in sorted(files):
            assert (
                not path.is_symlink()
                and path.is_file()
                and path.resolve().is_relative_to(OUT)
            )
            rel = str(path.relative_to(OUT))
            info = tarfile.TarInfo(rel)
            if path.suffix == ".log":
                body = redact(path.read_text(errors="replace")).encode()
                info.size = len(body)
                output.addfile(info, io.BytesIO(body))
            else:
                info.size = path.stat().st_size
                with path.open("rb") as stream:
                    output.addfile(info, stream)
    dest.with_suffix(".partial").replace(dest)
    print(name, len(files), dest.stat().st_size, digest(dest), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--native", action="store_true")
    opts = ap.parse_args()
    snapshot(opts.name, opts.tags, opts.native, opts.skip)
