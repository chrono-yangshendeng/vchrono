"""Extra matching-canvas controls, declared separately from the fixed 123-request matrix."""

import fcntl
import signal

from experiment import SCALE, job
from run import LOG, RAW, complete, execute, save


def controls():
    return [
        dict(**job(g, SCALE, 5, 768), purposes=["historical-geometry", "supplement"])
        for g in ("H1", "H2", "HF")
    ]


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupted)
    with (LOG / "allocation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = controls()
        save(RAW / "controls.json", rows)
        for j in rows:
            if not complete(j):
                execute(j["group"], [j])
    # Only launch in the CPU supervisor environment, after the GPU lock is released.
    from metrics import OUT, score

    # A clean replay may run the controls before postprocess.py has scored H4.
    OUT.mkdir(exist_ok=True)
    score(job("H4", SCALE, 5, 768))
    for j in rows:
        score(j)
