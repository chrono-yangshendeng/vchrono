"""Validate an interrupted trace prefix without synthesizing a successful session end."""

import argparse
import csv
import io
import json
import re
import zlib
from pathlib import Path

from experiment import HERE, digest, save
from snapshot import redact

RUN = "T_1798733392266377742"
SHA = "300a418c43df7d6c2d760bab8cdfb5561533910d3420435e68cf3a854e202286"


def prefix():
    path = HERE / "traces" / f"{RUN}.csv.gz.partial"
    assert digest(path) == SHA
    reader = zlib.decompressobj(16 + zlib.MAX_WBITS)
    body = reader.decompress(path.read_bytes()) + reader.flush()
    assert not reader.eof and body.endswith(b"\n")
    rows = list(csv.reader(io.StringIO(body.decode("ascii"))))
    assert len(rows) == 19801 and all(len(row) == 28 for row in rows)
    return rows


def main(raw_log):
    log = HERE / "logs" / (RUN + ".log")
    if raw_log:
        assert (
            digest(raw_log)
            == "eb5aa2259fd8382cfc0ee4eeda893b31c01be0d531d549ef549f1cfaf93c3b62"
        )
        log.write_text(redact(raw_log.read_text(errors="replace")))
    txt = log.read_text()
    rows = prefix()
    lo, hi = int(rows[1][0]), int(rows[-1][0])
    start = json.loads((HERE / "runs" / (RUN + ".json")).read_text())
    assert "idle_after" not in start and "exit_code" not in start
    saved = re.findall(r"\[B2\] saved (\S+) [0-9.]+ s ([0-9a-f]+)", txt)
    names = re.findall(r"\[B2\] starting (\S+)", txt)
    assert len(names) == len(saved) + 1 == 21 and names[-1] == "T8_P11_10s_720"
    for key, checksum in saved:
        meta = json.loads((HERE / "raw" / f"{key}.json").read_text())
        assert meta["run"] == RUN and meta["streams"]["sha256"].startswith(checksum)
        assert all(lo < r["start_ns"] < r["end_ns"] < hi for r in meta["ranks"])
    report = {
        "run": RUN,
        "state": "interrupted",
        "instance": "END",
        "pod_phase": "Terminated",
        "post_run_smi": None,
        "post_run_smi_error": "40001: instance not running",
        "released_registry_rows_verified_empty": 8,
        "log_end": txt.splitlines()[-1],
        "incomplete": names[-1],
        "complete_including_warmup": [k for k, _ in saved],
        "trace": f"traces/{RUN}.csv.gz.partial",
        "trace_sha": SHA,
        "gzip_eof": False,
        "samples": len(rows) - 1,
        "first_ns": lo,
        "last_ns": hi,
        "log_sha_redacted": digest(log),
    }
    if raw_log:
        report["log_sha_original"] = digest(raw_log)
        save(HERE / "interruption.json", report)
    else:
        prior = json.loads((HERE / "interruption.json").read_text())
        assert all(prior[k] == v for k, v in report.items())
    print(len(saved), "requests inside", len(rows) - 1, "complete sample rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path)
    main(parser.parse_args().log)
