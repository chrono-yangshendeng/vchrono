"""Decode previously saved blind ratings. Do not open the keys until scoring is frozen."""

from collections import Counter

from data import ROOT, load, write
from experiment import DEEP, digest

PAIRS = {
    "bf16": ("M", "H4"),
    "fast": ("MD3", "HS"),
    "m_delta": ("MD3", "M"),
    "h_delta": ("HS", "H4"),
    "w_delta": ("MW", "M"),
}
AXES = ["运镜", "主体与物理", "可见细节", "指令"]


def verdict(diff, tolerance=1):
    return "W" if diff > tolerance else "L" if diff < -tolerance else "T"


def compare(a, b):
    delta = [x - y for x, y in zip(a, b)]
    return {"outcome": verdict(sum(delta)), "diff": sum(delta), "axes": [verdict(d, 0) for d in delta]}


def tally(marks):
    c = Counter(marks)
    return {key: c[key] for key in "WTL"}


def decode():
    notes = ROOT / "masked.json"
    frozen = load(notes)
    ids = [f"P{i:02}_5s" for i in range(1, 13)] + [k + "_10s" for k in DEEP]
    assert set(frozen) == set(ids)
    data = {
        "axes": AXES,
        "pairs": PAIRS,
        "masked_sha256": digest(notes.read_bytes()),
        "note": "One label-masked agent inspection of time-sampled frames, not a human panel. Audio is separate.",
        "panels": {},
        "totals": {},
    }
    for key in ids:
        evidence = frozen[key]
        reveal = load(ROOT / "review" / (key + ".json"))
        assert set(reveal) == set(evidence) == set("ABCDE")
        assert set(reveal.values()) == {"M", "MD3", "MW", "H4", "HS"}
        ratings = {}
        for tag, (s, comment) in evidence.items():
            assert len(str(s)) == 4 and all(x in "12345" for x in str(s)) and len(comment) > 4
            ratings[reveal[tag]] = {"tag": tag, "scores": list(map(int, str(s))), "note": comment}
        results = {
            pair: compare(ratings[x]["scores"], ratings[y]["scores"]) for pair, (x, y) in PAIRS.items()
        }
        data["panels"][key] = {"ratings": ratings, "comparisons": results}
    for sec in (5, 10):
        data["totals"][str(sec)] = {}
        for pair in PAIRS:
            outcomes = [
                panel["comparisons"][pair]
                for key, panel in data["panels"].items()
                if key.endswith(f"_{sec}s")
            ]
            data["totals"][str(sec)][pair] = {
                "overall": tally(r["outcome"] for r in outcomes),
                "axes": [tally(r["axes"][i] for r in outcomes) for i in range(4)],
            }
    write(ROOT / "ratings.json", data)
    return data


if __name__ == "__main__":
    result = decode()
    for t, rows in result["totals"].items():
        for name, row in rows.items():
            print(t, name, row["overall"])
