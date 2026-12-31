"""Snapshot only committed measurements, corresponding media and narrow failure evidence."""

import argparse
import io
import json
import re
import tarfile
from pathlib import Path

from measure import CONFIG, OUT, WORK, sglang_stages, sha


def failure(path):
    """No hostnames, free-form log segments, addresses, paths or RPC envelopes."""
    log = path.read_text(errors="replace")
    oom = re.search(
        r"Tried to allocate ([0-9.]+ [MG]iB).*?total capacity of ([0-9.]+ GiB)"
        r" of which ([0-9.]+ [MG]iB) is free",
        log,
    )
    signals = [
        term
        for term in [
            "self.peer_weights.restore()",
            "neon_tile.project(",
            "cuda_utils.c",
            "Python.h: No such file",
            "ag_op.wait()",
            "Protect requires 8 SM103 GPUs",
            "cache_dit",
            "CUDA out of memory",
            "FlashInferExperts",
            "not enough memory",
            "torch.OutOfMemoryError",
            "AssertionError",
            "Illegal instruction",
            "illegal memory access",
            "KeyError",
            "FileNotFoundError",
            "ModuleNotFoundError",
            "ValueError",
            "ImportError",
            "RuntimeError",
            "OutOfMemoryError",
        ]
        if term in log
    ]
    frames = re.findall(
        r'File "[^"\n]*/([A-Za-z0-9_]+\.py)", line (\d+), in ([A-Za-z0-9_]+)', log
    )
    return {
        "markers": signals,
        "oom_request_total_free": list(oom.groups()) if oom else None,
        "steps": [int(t) for t in re.findall(r"\[magi2\] step (\d+)/16", log)],
        "frames": list(dict.fromkeys(":".join(t) for t in frames))[:50],
    }


def snapshot(dest, groups, omit, with_runs, with_dual):
    with tarfile.open(dest, "x") as tar:

        def add(p):
            assert p.is_file() and not p.is_symlink()
            tar.add(p, arcname=str(p.relative_to(OUT)), recursive=False)

        def inline(name, value):
            data = json.dumps(
                value, indent=2, ensure_ascii=False, allow_nan=False
            ).encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        exported = []
        for j in CONFIG["jobs"]:
            k = j["id"]
            if (groups and j["group"] not in groups) or k in omit:
                continue
            record = OUT / f"raw/{k}.json"
            if not record.exists():
                continue
            r = json.loads(record.read_text())
            if not r.get("nvml"):
                continue
            media, trace = OUT / f"native/{k}.mp4", OUT / "raw" / r["nvml"]["trace"]
            assert sha(media.read_bytes()) == r["streams"]["sha256"]
            assert sha(trace.read_bytes()) == r["nvml"]["sha256"]
            assert j["prompt_sha256"] == r["prompt_sha256"] and k == r["id"]
            for p in (media, trace):
                add(p)
            if CONFIG["profiles"][j["group"]]["engine"] == "sglang" and not r[
                "evidence"
            ].get("stage_clock"):
                # The first S session emitted several print() writes per
                # rank and line. Keep unambiguous engine timings only. Never
                # infer or repair interleaved CUDA numbers by magnitude.
                text = (OUT / "logs" / f"{r['run']}.log").read_text(errors="replace")
                window = text.split(f'B1 {{"state": "timing", "id": "{k}"', 1)[1]
                window = window.split(f'B1 {{"state": "saved", "id": "{k}"', 1)[0]
                r["stages"], proof = sglang_stages(window)
                r["evidence"].pop("stage_ranks", None)
                r["evidence"].update(
                    proof,
                    discarded="interleaved per-rank CUDA stdout",
                    pre_export_sha256=sha(record.read_bytes()),
                )
                inline(str(record.relative_to(OUT)), r)
            else:
                add(record)
            exported.append(k)
        if with_runs:
            for run in sorted((OUT / "runs").glob("*.json")):
                if run.name.endswith(".env.json"):
                    continue
                r = json.loads(run.read_text())
                if r["exit"]:
                    r["failure"] = failure(OUT / "logs" / (r["run"] + ".log"))
                inline("runs/" + run.name, r)
                env = run.with_suffix(".env.json")
                if env.is_file():
                    add(env)
                for key in ("init", "failed"):
                    if r.get(key):
                        p = OUT / "raw" / r[key]["trace"]
                        assert sha(p.read_bytes()) == r[key]["sha256"]
                        add(p)
            if (WORK / "checksums.json").is_file():
                inline(
                    "checksums.json", json.loads((WORK / "checksums.json").read_text())
                )
            for rank in sorted((OUT / "tiles").glob("rank_*.json")):
                add(rank)
        if with_dual:
            from replicas import summarize

            root = OUT / "dual"
            summary = summarize(root)
            assert summary == json.loads((root / "summary.json").read_text())
            add(root / "summary.json")
            for slot in ("0", "1"):
                folder = root / slot
                for run in sorted((folder / "runs").glob("*.json")):
                    add(run)
                for trace in sorted((folder / "raw").glob("*.csv.gz")):
                    add(trace)
                for path in sorted((folder / "raw").glob("*.json")):
                    meta = json.loads(path.read_text())
                    video = folder / "native" / (path.stem + ".mp4")
                    assert sha(video.read_bytes()) == meta["streams"]["sha256"]
                    add(path)
                    add(video)
    print(dest.name, dest.stat().st_size, len(exported), exported)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--omit", nargs="*", default=[])
    parser.add_argument("--runs", action="store_true")
    parser.add_argument("--dual", action="store_true")
    args = parser.parse_args()
    snapshot(args.dest, args.groups, args.omit, args.runs, args.dual)
