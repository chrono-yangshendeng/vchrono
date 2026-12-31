"""Adjacent native frames around the P06 residual spikes and P10 turn changes."""

from PIL import Image, ImageDraw

from records import HERE, load
from render import NAMES, b1, original

CASES = {"P06": [53, 54, 55, 72, 73, 74], "P10": [7, 25, 32, 39, 56, 90]}


def detail(scene, frames):
    tags = ["B", "S80", "S90", "S95"]
    width, height, bar = 576, 324, 56
    sheet = Image.new(
        "RGB", (len(frames) * (width + 4) - 4, (height + bar) * len(tags)), "#13253a"
    )
    draw = ImageDraw.Draw(sheet)
    for j, tag in enumerate(tags):
        clip = original(tag, scene, 5)
        key = clip.stem
        motion = load(HERE / "scores" / (key + ".json"))["motion"]["trace"]
        faces = load(HERE / "faces.json")["results"].get(key)
        for i, (number, frame) in enumerate(
            zip(frames, b1.frames(clip, frames), strict=True)
        ):
            x, y = i * (width + 4), j * (height + bar)
            draw.text((x + 12, y + 5), NAMES[tag], fill="#a3ecd8", font=b1.font(19))
            draw.text(
                (x + width - 12, y + 5),
                f"{scene}    f{number}   {number / 25:.2f}s",
                anchor="ra",
                fill="#ffffff",
                font=b1.font(18),
            )
            if scene == "P06":
                sec, flow, _, _, residual = motion[number - 1]
                assert abs(sec - number / 25) < 1e-5
                status = f"f{number - 1} > f{number}     flow {flow:.0f} px/s     warped MAE {residual:.1f}"
            else:
                sec, left, right = faces["trace"][number]
                assert abs(sec - number / 25) < 1e-5
                status = (
                    "L / R: unavailable"
                    if left is None
                    else f"lip gap / width     L {left:.3f}     R {right:.3f}"
                )
            draw.text((x + 12, y + 30), status, font=b1.font(16), fill="#e0e6ed")
            sheet.paste(
                frame.resize((width, height), Image.Resampling.LANCZOS), (x, y + bar)
            )
    dst = HERE / "sheets" / f"{scene}_detail.png"
    dst.parent.mkdir(exist_ok=True)
    sheet.save(dst, compress_level=4)
    assert dst.stat().st_size < 20 * 2**20


if __name__ == "__main__":
    for name, indices in CASES.items():
        detail(name, indices)
