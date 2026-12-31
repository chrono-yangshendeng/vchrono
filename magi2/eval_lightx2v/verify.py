"""Check that every plotted claim round-trips to native evidence and source hashes."""

import argparse
import base64
import hashlib
import json
import math

import av
from PIL import Image

from experiment import CASES, HERE, STOCK, digest, jobs
from records import load, parse, read, samples


def verify_run_evidence():
    from recover import RUN
    from recover import main as verify_prefix

    sessions = [load(path) for path in (HERE / "runs").glob("*.json")]
    assert [r["run"] for r in sessions if "idle_after" not in r] == [RUN]
    verify_prefix(None)
    for run in sessions:
        name = run["run"]
        assert samples(name) and (HERE / "logs" / (name + ".log")).is_file()
    assert set(STOCK) == {r["group"] for r in sessions if r["kind"] == "stock"}
    for mode in ("gates", "port"):
        last = max(
            r["run"] for r in sessions if r["group"] == mode and r["exit_code"] == 0
        )
        for i in range(8):
            check = load(HERE / "tests" / f"{last}.{i}.json")
            assert (check["major"], check["minor"], check["sms"]) == (10, 0, 148)
            if mode == "gates":
                assert check["negotiation"] == [False, False]
                assert all(
                    "SM120" in check[k]["reason"] for k in ("nvfp4_attn", "nvfp4_moe")
                )
            else:
                assert check["forced_exchange"]["max_error"] == 0
                assert (
                    min(
                        check[k]["cos"]
                        for k in ("dense_port", "sparse_full", "pruned_oracle")
                    )
                    > 0.995
                )
                assert check["fa4"]["cos"] > 0.9999 and check["selector"]["ok"]
    for tag in ("gluon-dense", "gluon-sparse"):
        assert any(
            "nvvm.wgmma" in p.read_text() for p in (HERE / "logs").glob(tag + "_*.log")
        )
    assert load(HERE / "bf16.json") == load(
        HERE.parent / "eval_rba_sparse/checksums.json"
    )
    assert len(load(HERE / "fp8.json")) == 52
    print("closed sessions", len(sessions) - 1, "interrupted", RUN)


def verify_data(native, partial):
    data = load(HERE / "data.json")
    measured = {r["id"]: r for r in data["measured"]}
    assert (
        len(measured)
        == len(read(HERE / "measurements.csv"))
        == len(list((HERE / "raw").glob("*.json")))
    )
    inputs = {
        (r["scene"], r["seconds"]): r
        for r in load(HERE.parent / "eval_complex_h3/prompts/manifest.json")
    }
    for key, row in measured.items():
        path = HERE / row["path"]
        assert parse(path) == row
        raw = load(path)
        if row["role"] == "warmup":
            continue
        if row["scene"] == "WOK":
            prompt = (HERE.parent / "scripts/vivid_prompt.txt").read_text().strip()
            assert hashlib.sha256(prompt.encode()).hexdigest() == row["prompt_sha256"]
        else:
            text = inputs[row["scene"], min(15, row["sec"])]
            assert text["magi"]["prompt_sha256"] == row["prompt_sha256"]
            if text["first_frame"]:
                assert raw["image_sha256"] == digest(
                    HERE.parent / "eval_complex_h3" / text["first_frame"]
                )
        if native and row["role"] not in ("repeat", "prime"):
            assert digest(HERE / "native" / (key + ".mp4")) == row["sha256"]
        assert math.isclose(row["fps"] / row["n"], row["per_gpu"])
        assert row["seed"] == 42 and row["crf"] == 18
    assert all((HERE / r["path"]).exists() for r in data["comparisons"])
    for r in data["quality"]:
        score = load(HERE / "scores" / (r["id"] + ".json"))
        if r["id"] != r["reference"]:
            assert len(score["metrics"]["lpips_by_frame"]) == r["frames"]
            assert all(
                math.isfinite(r[k]) for k in ("ssim", "lpips", "pcm_cos", "stft_cos")
            )
        assert len(score["motion"]["trace"]) == r["frames"] - 1
    print(
        "observations",
        len(measured),
        "comparisons",
        len(data["comparisons"]),
        "quality",
        len(data["quality"]),
    )
    if partial:
        return
    assert len(measured) == 116 and not data["expansion"]
    finished = [r for r in measured.values() if r["role"] != "warmup"]
    assert len(finished) == 111 and sum(r["frames"] for r in finished) == 19464
    assert sum(r["samples"] for r in finished) == 63734
    assert sum(r["checked_lists"] for r in finished) == 2354872320
    repeats = [r for r in finished if r["role"] == "repeat"]
    assert len(repeats) == 19
    for r in repeats:
        assert r["sha256"] == measured[r["repeat_of"]]["sha256"]
        shape = (1280, 720) if r["target"] == 720 else (896, 512)
        assert (r["width"], r["height"]) == shape
    assert len({r["id"] for r in data["comparisons"]}) == 77
    interrupted = load(HERE / "interruption.json")
    assert {k for k, v in measured.items() if v["trace_prefix"]} == set(
        interrupted["complete_including_warmup"]
    )
    assert interrupted["incomplete"] not in measured
    assert {r["group"] for r in measured.values()} == {"B", "T", "S80", "S90", "S95"}
    for tag in ("B", "T", "S80", "S90", "S95"):
        for job in jobs(tag, 8):
            missing = tag == "T" and (
                job["sec"] == 15
                or (job["sec"] == 10 and job["scene"] in ("P11", "WOK"))
            )
            assert (job["id"] in measured) != missing, job["id"]
        pairs = {
            (r["scene"], r["seconds"])
            for r in data["quality"]
            if r["group"] == tag and r["id"].startswith(tag + "8_")
        }
        assert set(CASES) - pairs == (
            {("P11", 10), ("WOK", 10)} if tag == "T" else set()
        )
    assert len(data["quality"]) == 145
    assert len(read(HERE / "bridge.csv")) == 24
    controls = read(HERE / "controls.csv")
    assert len({r["id"] for r in controls}) == len(controls) == 45
    for r in controls:
        trial, ref = (measured[r[key]] for key in ("id", "reference"))
        assert ref["group"] == "T" and trial["group"] in ("S80", "S90", "S95")
        assert trial["sha256"] == r["sha256"] and ref["sha256"] == r["ref_sha256"]
        for k in ("prompt_sha256", "scene", "sec", "frames", "seed", "target", "rate"):
            assert trial[k] == ref[k]
        detail = load(HERE / "controls" / f"{r['id']}--{r['reference']}.json")
        assert len(detail["lpips_by_frame"]) == trial["frames"]
        for k in ("psnr_db", "ssim", "lpips", "pcm_cos", "stft_cos"):
            assert float(r[k]) == detail[k] and math.isfinite(detail[k])


def verify_media():
    main = (HERE / "index.html").read_text()
    payload = json.loads(
        main.split('<script id="payload" type="application/json">', 1)[1].split(
            "</script>", 1
        )[0]
    )
    assert payload["data"] == load(HERE / "data.json")
    for key, content in payload["csv"].items():
        assert content == (HERE / (key + ".csv")).read_text()
    for row in read(HERE / "controls.csv"):
        for key, value in payload["paired"][row["id"]].items():
            assert float(row[key]) == value
    for name, encoded in payload["images"].items():
        assert (
            base64.b64decode(encoded) == (HERE / "charts" / f"{name}.png").read_bytes()
        )
    assert (HERE / "index.html").stat().st_size < 98_000_000
    count = grids = 0
    for scene, sec in CASES:
        key = f"{scene}_{sec}s"
        assert all(
            tag in payload["media"][key]["clips"] for tag in ("B", "S80", "S90", "S95")
        )
        if sec == 5:
            assert "T" in payload["media"][key]["clips"]
    for key, r in load(HERE / "media.json").items():
        assert r["sha256"] == digest(HERE / r["sheet"])
        assert len(r["frames"]) == 4 and payload["media"][key]["note"]
        for tag, info in r["clips"].items():
            assert (
                hashlib.sha256(
                    base64.b64decode(payload["media"][key]["clips"][tag])
                ).hexdigest()
                == info["sha256"]
            )
            count += 1
        for item in r["grids"].values():
            path = HERE / item["path"]
            assert digest(path) == item["sha256"]
            with av.open(str(path)) as video:
                assert (
                    video.streams.video[0].frames == 25 * payload["media"][key]["sec"]
                )
                assert len(video.streams.audio) == 4 and all(
                    s.codec_context.name == "aac" and s.codec_context.channels == 2
                    for s in video.streams.audio
                )
                assert [s.metadata["handler_name"] for s in video.streams.audio] == [
                    payload["names"][tag] for tag in item["tracks"]
                ]
            grids += 1
    for folder in ("sheets", "charts"):
        for path in (HERE / folder).glob("*.png"):
            with Image.open(path) as img:
                assert img.width >= 1900 and path.stat().st_size < 20 * 2**20
                img.verify()
    print("proxies", count, "four-track grids", grids)
    assert grids == 46 and count == 147


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--native", action="store_true")
    args = ap.parse_args()
    verify_run_evidence()
    verify_data(args.native, args.partial)
    if not args.partial:
        verify_media()
