"""Follow-up motion and contact checks, preserving each masked sheet's row order."""

from compose import folder, review_slice
from experiment import ROOT

TIMES = {
    "P01": [1.6, 2.2, 2.6, 3.2, 4.5],
    "P02": [1.6, 1.92, 2.24, 2.6, 4.3],
    "P03": [0.9, 1.7, 2.6, 3.5, 4.2],
    "P04": [1.7, 2.3, 2.7, 3.4, 3.7],
    "P05": [1.84, 2.16, 2.48, 2.8, 3.36],
    "P06": [1.6, 2.2, 2.8, 3.5, 4.2],
    "P07": [1.2, 2.5, 3.7, 4.2, 4.8],
    "P08": [1.6, 2.6, 3.25, 3.9, 4.45],
    "P09": [0.7, 1.4, 2.4, 3.4, 4.2],
    "P10": [0.8, 1.7, 2.4, 3.6, 4.5],
    "P11": [0.6, 1.4, 2.4, 3.4, 4.1],
    "P12": [1.6, 2.1, 2.4, 2.8, 3.4],
}
CROP = {"P03": (0.17, 0.05, 0.83, 0.71), "P08": (0.12, 0.06, 0.92, 0.86)}

if __name__ == "__main__":
    dst = folder(ROOT / "details")
    for sec in (5, 10):
        for scene, points in TIMES.items():
            name = f"{scene}_{sec}s"
            if not (ROOT / "review" / (name + ".json")).exists() or (dst / (name + ".png")).exists():
                continue
            review_slice(scene, sec, [s * sec / 5 for s in points], CROP.get(scene), dst / (name + ".png"))
            print(name, flush=True)
