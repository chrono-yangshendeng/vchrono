"""Secondary controls at fixed weights. These do not replace the BF16 references."""

import csv

from score import ROOT, a1, perceptual, read, store, verified


def compare(key, control):
    left, row = verified(ROOT, key)
    right, base = verified(ROOT, control)
    for k in ("prompt_sha256", "image_sha256", "seed", "task", "fps", "sec", "target"):
        assert row.get(k) == base.get(k), (key, control, k)
    src = row["streams"]
    ref = base["streams"]
    frames = int(src["video"]["nb_read_frames"])
    assert frames == int(ref["video"]["nb_read_frames"])
    dest = ROOT / "controls" / f"{key}--{control}.json"
    if dest.exists():
        old = read(dest)
        assert old["sha256"] == src["sha256"] and old["ref_sha256"] == ref["sha256"]
        return
    result = a1.compare(left, right, a1.pcm(left), native=True)
    if src["sha256"] == ref["sha256"]:
        result.update(lpips=0.0, lpips_by_frame=[0.0] * frames)
    else:
        result.update(perceptual(left, right, frames, 720))
    result.update(
        id=key,
        sha256=src["sha256"],
        ref_sha256=ref["sha256"],
        scene=row["scene"],
        sec=row["sec"],
        group=row["group"],
        n=row["n"],
    )
    store(dest, result)
    print(key, control, result["lpips"], result["pcm_cos"], flush=True)


def main():
    for p in sorted((ROOT / "raw").glob("*.json")):
        row = read(p)
        if (
            row["role"] not in ("first", "panel")
            or row["target"] != 720
            or row["sec"] > 15
        ):
            continue
        tag = row["group"]
        if row["n"] == 4:
            source = tag + "8"
        elif tag in ("S80", "S90", "S95", "G", "W", "Z", "F"):
            source = "T8"
        else:
            continue
        control = source + "_" + row["id"].split("_", 1)[1]
        if (ROOT / "native" / (control + ".mp4")).exists():
            compare(row["id"], control)
    fields = [
        "id",
        "group",
        "n",
        "scene",
        "sec",
        "reference",
        "psnr_db",
        "ssim",
        "lpips",
        "pcm_cos",
        "stft_cos",
        "sha256",
        "ref_sha256",
    ]
    with (ROOT / "controls.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for p in sorted((ROOT / "controls").glob("*.json")):
            writer.writerow(read(p))


if __name__ == "__main__":
    main()
