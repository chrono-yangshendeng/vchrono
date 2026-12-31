"""Extra P02 checks: long-context Protect, cache controls and four-card paths."""

from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from corpus import HERE, clip_path, key, load, verified
from measure import save, sha
from media import contact, frame_numbers
from quality import a1, perceptual


def stack(dest, panels):
    """Keep durations in separate bands, never compare different frame rates."""
    with TemporaryDirectory() as folder:
        pages = []
        for i, (sec, groups, numbers) in enumerate(panels):
            path = Path(folder) / f"panel{i}.png"
            clips = [(g, verified(clip_id(g, sec))[0]) for g in groups]
            contact("P02", sec, clips, path, False, numbers)
            with Image.open(path) as image:
                pages.append(image.copy())
        height = sum(p.height for p in pages) + 12 * (len(pages) - 1)
        combined = Image.new("RGB", (pages[0].width, height), "white")
        top = 0
        for image in pages:
            combined.paste(image, (0, top))
            top += image.height + 12
        combined.save(dest, compress_level=4)
    return sha(dest.read_bytes())


def clip_id(group, sec):
    return key(group, "P02", sec)


def main():
    target = HERE / "extensions.json"
    data = (
        load(target)
        if target.exists()
        else {
            "note": "P02, one seed; extra pairs, never included in the twelve-sample medians.",
            "pairs": {},
        }
    )
    for sec in (15, 10, 5):
        pairs = [
            ("LX", "D"),
            ("HX", "D"),
            ("LX", "HX"),
            ("HX", "H"),
            ("R4B", "S4B"),
            ("R4B_repeat", "R4B"),
            ("R4B_repeat", "D"),
        ]
        if sec == 15:
            pairs += [
                ("P15", "D"),
                ("P15", "H"),
                ("H", "D"),
                ("S", "D"),
                ("SF", "D"),
                ("SU", "D"),
                ("H", "S"),
                ("P15", "S"),
                ("SF", "S"),
                ("SU", "S"),
                ("R4B", "D"),
                ("S4B", "D"),
                ("S4B", "S"),
            ]
        for a, b in pairs:
            test, ref = clip_id(a, sec), clip_id(b, sec)
            if not all(clip_path(k).is_file() for k in (test, ref)):
                continue
            p, x = verified(test)
            q, y = verified(ref)
            assert all(
                x[k] == y[k] for k in ("prompt_sha256", "size", "seed", "steps", "fps")
            )
            if x.get("repeat_of") == ref:
                assert x["run"] == y["run"] and y["tick"][1] < x["tick"][0]
            ident = f"{test}:{ref}"
            hashes = [r["streams"]["sha256"] for r in (x, y)]
            if ident in data["pairs"]:
                assert data["pairs"][ident]["sha256"] == hashes
                continue
            n = int(x["streams"]["video"]["nb_read_frames"])
            assert int(y["streams"]["video"]["nb_read_frames"]) == n
            result = a1.compare(p, q, a1.pcm(p), native=True)
            if hashes[0] == hashes[1]:
                result.update(lpips=0, lpips_by_frame=[0] * n)
            else:
                result.update(perceptual(p, q, n))
            result.update(sha256=hashes, frames=n)
            data["pairs"][ident] = result
            save(target, data)
            print(ident, result["lpips"], result["pcm_cos"], flush=True)
    if all(clip_path(key(g, "P02", 15)).is_file() for g in ("D", "H", "P15")):
        dest = HERE / "sheets/long.png"
        peaks = []
        for g in ("H", "P15"):
            dist = data["pairs"][f"{g}_P02_15s_720:D_P02_15s_720"]["lpips_by_frame"]
            peaks.append(dist.index(max(dist)))
        # Preserve the predefined four frames. Add a second panel with the
        # worst LPIPS frame for each approximation and a nearby context frame.
        focus = sorted({i for n in peaks for i in (n, n + 4 if n < 371 else n - 4)})
        assert len(focus) == 4, "Select unique neighbor frames for overlapping peaks"
        data["keyframes"] = [frame_numbers("P02", 15), focus]
        data["sheet_sha256"] = stack(
            dest, [(15, ["D", "H", "P15"], numbers) for numbers in data["keyframes"]]
        )
        save(target, data)
    panels = []
    for sec in (5, 10, 15):
        groups = [
            g
            for g in ("D", "R4B", "R4B_repeat", "S4B")
            if clip_path(clip_id(g, sec)).is_file()
        ]
        if "R4B" in groups:
            panels.append((sec, groups, frame_numbers("P02", sec)))
    if panels:
        data["four_card"] = {
            "bands": panels,
            "sha256": stack(HERE / "sheets/four.png", panels),
        }
        save(target, data)


if __name__ == "__main__":
    main()
