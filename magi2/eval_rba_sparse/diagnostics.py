"""Frame-aligned motion and speech checks; no lag search or manual time alignment."""

from itertools import groupby

import numpy as np

from corpus import HERE, clip_path, key, load, verified
from measure import CONFIG, save
from quality import a1

GROUPS = ("D", "H", "P", "S4B", "O", "ON", "S", "SF", "SU", "A1MD3", "A1M")


def audio(k, activity):
    samples = a1.pcm(verified(k)[0])
    spectrum = a1.spectrum(samples)
    n = len(spectrum)
    centers = 0.02 + 0.01 * np.arange(n)
    mask = np.zeros(n, dtype=bool)
    for start, end in activity:
        mask |= (centers >= start) & (centers < end)
    frames = np.lib.stride_tricks.sliding_window_view(samples, 1764, axis=0)[::441]
    power = np.mean(frames**2, axis=(1, 2))
    assert n == len(power)
    return spectrum, power, mask


def longest(mask):
    return max((sum(1 for _ in it) for val, it in groupby(mask) if val), default=0)


def speech_comparison(ref, sample):
    count = min(len(ref[0]), len(sample[0]))
    mr, pr, active = [x[:count] for x in ref]
    mt, pt, voice = [x[:count] for x in sample]
    union = (active | voice).sum()
    loud_ref = active & (pr >= 1e-4)
    return {
        "frames10ms": count,
        "reference_voice_frames": int(active.sum()),
        "vad_iou": a1.finite((active & voice).sum() / union) if union else None,
        "voice_stft_cos": a1.cosine(mt[active], mr[active]),
        "longest_energy_drop_ms": 10 * longest(loud_ref & (pt < 10**-5.5)),
    }


def lips(ref, test):
    original = np.asarray(ref["trace"], dtype=np.float64)
    observed = np.asarray(test["trace"], dtype=np.float64)
    assert np.array_equal(original[:, 0], observed[:, 0])
    delta = observed[:, 1:] - original[:, 1:]
    valid = np.isfinite(delta).all(axis=1)
    # Foreshortening can shrink the projected mouth width. Keep the raw
    # statistic and report sensitivity on a bounded subset, without winsorizing.
    bounded = valid & (np.maximum(original[:, 1:], observed[:, 1:]) <= 1).all(axis=1)
    return {
        "common_visible": int(valid.sum()),
        "lip_aperture_mae": a1.finite(np.abs(delta[valid]).mean())
        if valid.any()
        else None,
        "common_visible_le1": int(bounded.sum()),
        "lip_aperture_mae_le1": a1.finite(np.abs(delta[bounded]).mean())
        if bounded.any()
        else None,
        "p90_per_target_turn": test["summary"]["windows"],
    }


def main():
    faces = load(HERE / "faces.json")["results"]
    speech = load(HERE / "speech.json")["results"]
    results = {}
    for scene, sec in CONFIG["panel"]:
        dense = key("D", scene, sec)
        reference = load(HERE / "scores" / f"{dense}.json")
        ref_flow = np.array(reference["motion"]["trace"])[:, 1].astype(float)
        if dense in speech:
            ref_audio = audio(dense, speech[dense]["activity_s"])
        for group in GROUPS:
            k = key(group, scene, sec)
            path = HERE / "scores" / f"{k}.json"
            if not path.is_file() or not clip_path(k).exists():
                continue
            row = load(path)
            assert verified(k)[1]["streams"]["sha256"] == row["sha256"]
            flow = np.array(row["motion"]["trace"])[:, 1].astype(float)
            assert len(flow) == len(ref_flow)
            entry = {
                "reference": dense,
                "motion_mae_px_s": a1.finite(np.abs(ref_flow - flow).mean()),
                "motion_r": a1.finite(np.corrcoef(ref_flow, flow)[0, 1]),
                "flow_p90": row["motion"]["p90_flow_px_s"],
            }
            if dense in row["refs"]:
                lpips = row["refs"][dense]["lpips_by_frame"]
                entry["worst_frame"] = int(np.argmax(lpips))
                entry["worst_lpips"] = max(lpips)
            if k in speech and dense in speech:
                assert row["sha256"] == speech[k]["sha256"]
                entry.update(
                    speech_comparison(ref_audio, audio(k, speech[k]["activity_s"]))
                )
            if k in faces:
                assert row["sha256"] == faces[k]["sha256"]
                if scene == "P03":
                    entry["dolly_zoom"] = faces[k]["summary"]
                else:
                    entry.update(lips(faces[dense], faces[k]))
            results[k] = entry
    save(
        HERE / "diagnostics.json",
        {
            "motion": "A1 per-frame optical flow magnitude, Pearson r and MAE vs D. Includes object motion and artifacts.",
            "speech": "40 ms Hann, 10 ms hop. D VAD window centers choose both stereo spectra. IoU uses both VAD masks. "
            "Drop = longest contiguous run of hops with D voice and D power >= -40 dBFS, tested power < -55 dBFS. "
            "Energy is not intelligibility. No lag fit.",
            "lips": "Absolute change of gap/width vs D, both sides on common visible frames only. "
            "The le1 sensitivity check excludes a frame if any of the four ratios exceeds one. Not a sync score.",
            "results": results,
        },
    )
    print(
        len(results),
        "clips;",
        sum("voice_stft_cos" in r for r in results.values()),
        "speech comparisons",
    )


if __name__ == "__main__":
    main()
