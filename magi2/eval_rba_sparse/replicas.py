"""True two-replica capacity test. Run separately with all eight cards reserved."""

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from measure import HERE, OUT, WORK, save, sha
from run import check_idle


def one(slot, gate, jobs):
    subset = ",".join(str(4 * slot + i) for i in range(4))
    output = OUT / "dual" / str(slot)
    output.mkdir(parents=True, exist_ok=True)
    # Keep uniquely named warmup failures, never combine slots or wall
    # clocks from two launches that already published a measured request.
    assert not list((output / "raw").glob("*.json"))
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=subset,
        B1_RESERVED=subset,
        OUT=str(output),
        B1_GATE=str(gate),
        B1_SLOT=str(slot),
        B1_PORT=str(32550 + 100 * slot),
    )
    try:
        subprocess.run(
            [sys.executable, "-u", HERE / "run.py", "S4B", "--only", *jobs],
            env=env,
            check=True,
            stdin=subprocess.DEVNULL,
            close_fds=True,
        )
    except BaseException:
        (gate / "abort").touch()
        raise


def summarize(folder):
    result = []
    for sec in (5, 10):
        first = f"S4B_P02_{sec}s_720"
        k = first + "_repeat"
        a, b = [
            json.loads((folder / str(slot) / "raw" / (k + ".json")).read_text())
            for slot in (0, 1)
        ]
        for slot, obs in enumerate((a, b)):
            root = folder / str(slot)
            prime = json.loads((root / "raw" / (first + ".json")).read_text())
            run = json.loads((root / "runs" / f"{obs['run']}.json").read_text())
            assert run["cards"] == list(range(slot * 4, slot * 4 + 4))
            assert run["idle"] and run["exit"] == 0
            assert obs["repeat_of"] == first and obs["run"] == prime["run"]
            assert obs["tick"][0] > prime["tick"][1]
            for r in (obs, prime):
                meta = r["nvml"]
                assert (
                    sha((root / "raw" / meta["trace"]).read_bytes()) == meta["sha256"]
                )
        assert a["prompt_sha256"] == b["prompt_sha256"] and a["seed"] == b["seed"] == 42
        skew = abs(a["tick"][0] - b["tick"][0])
        assert skew < 0.5, skew
        wall = max(a["tick"][1], b["tick"][1]) - min(a["tick"][0], b["tick"][0])
        frames = sum(int(r["streams"]["video"]["nb_read_frames"]) for r in (a, b))
        result.append(
            {
                "sec": sec,
                "request": k,
                "runs": [a["run"], b["run"]],
                "wall_s": wall,
                "start_skew_ms": skew * 1000,
                "frames": frames,
                "latencies": [a["e2e_s"], b["e2e_s"]],
                "fps": frames / wall,
                "per_gpu": frames / wall / 8,
                "gpu_seconds_per_video": wall * 8 / 2,
                "peak_gib": max(a["nvml"]["peak_gib"], b["nvml"]["peak_gib"]),
            }
        )
    return result


if __name__ == "__main__":
    assert (
        os.environ["B1_RESERVED"]
        == os.environ["CUDA_VISIBLE_DEVICES"]
        == "0,1,2,3,4,5,6,7"
    )
    assert check_idle(list(range(8)))
    jobs = [f"S4B_P02_{t}s_720{suffix}" for t in (5, 10) for suffix in ("", "_repeat")]
    assert not list((OUT / "dual").glob("*/raw/*.json"))
    gate = Path(tempfile.mkdtemp(dir=WORK / "tmp"))
    with ThreadPoolExecutor(2) as pool:
        runs = [pool.submit(one, s, gate, jobs) for s in (0, 1)]
        for run in runs:
            run.result()
    assert check_idle(list(range(8)))
    save(OUT / "dual/summary.json", summarize(OUT / "dual"))
