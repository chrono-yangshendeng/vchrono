"""CPU ASR with no prompt or vocabulary hints. CER is a diagnostic, not a transcript verdict."""

import json
import subprocess
import unicodedata
from importlib.metadata import version

import imageio_ffmpeg
import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps
from huggingface_hub import snapshot_download

from experiment import ROOT, digest, plan

MODEL = "Systran/faster-whisper-small"
REVISION = "536b0662742c02347bc0e980a01041f333bce120"
VAD = {"threshold": 0.5, "min_speech_duration_ms": 100, "min_silence_duration_ms": 150}
SCRIPT = {
    "P09": ("en", "Max! The map? Back pocket! Move!"),
    "P10": ("zh", "准备好没？没问题！慢半拍。马上来！"),
}


def chars(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())


def cer(a, b):
    a, b = chars(a), chars(b)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(last[j] + 1, row[-1] + 1, last[j - 1] + (x != y)))
    return round(row[-1] / len(a), 4)


if __name__ == "__main__":
    weights = snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.bin", "*.json", "*.txt"])
    recognizer = WhisperModel(weights, device="cpu", compute_type="int8", cpu_threads=4)
    out = ROOT / "speech.json"
    info = (
        json.loads(out.read_text())
        if out.exists()
        else {
            "model": MODEL,
            "revision": REVISION,
            "prompts": False,
            "input": "ffmpeg decoded, mono, 16000 Hz float32",
            "device": "cpu",
            "compute_type": "int8",
            "note": "ASR only. Target language supplied. No speaker attribution, dialect normalization, lip or listening scores.",
            "utterances": SCRIPT,
            "results": {},
        }
    )
    info["faster_whisper"] = version("faster-whisper")
    info["vad"] = {
        **VAD,
        "note": "Post-hoc Silero speech intervals without padding; a second transcription uses 200 ms padding. "
        "Do not replace the primary unfiltered CER or equate an ASR omission with a missing line.",
    }
    for case in plan():
        scene, key = case["scene"], case["id"]
        path = ROOT / "native" / (key + ".mp4")
        if scene not in SCRIPT or not path.exists():
            continue
        sha = digest(path.read_bytes())
        assert sha == json.loads((ROOT / "raw" / (key + ".json")).read_text())["streams"]["sha256"]
        saved = info["results"].get(key, {})
        if saved.get("sha256") == sha and "activity_s" in saved:
            continue
        language, expected = SCRIPT[scene]
        decoded = subprocess.check_output(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "f32le",
                "-",
            ]
        )
        pcm = np.frombuffer(decoded, dtype="<f4")
        settings = {
            "language": language,
            "beam_size": 5,
            "temperature": 0,
            "word_timestamps": True,
            "condition_on_previous_text": False,
        }
        segments, _ = recognizer.transcribe(pcm, vad_filter=False, **settings)
        segments = list(segments)
        text = "".join(s.text for s in segments).strip()
        words = [
            {"s": round(w.start, 3), "end": round(w.end, 3), "text": w.word, "p": round(w.probability, 4)}
            for s in segments
            for w in s.words
        ]
        times = get_speech_timestamps(pcm, VadOptions(**VAD, speech_pad_ms=0))
        filtered, _ = recognizer.transcribe(
            pcm, vad_filter=True, vad_parameters=VadOptions(**VAD, speech_pad_ms=200), **settings
        )
        check = "".join(s.text for s in filtered).strip()
        info["results"][key] = {
            "sha256": sha,
            "text": text,
            "cer": cer(expected, text),
            "words": words,
            "activity_s": [[round(t[k] / 16000, 3) for k in ("start", "end")] for t in times],
            "vad_text": check,
            "vad_cer": cer(expected, check),
        }
        temp = out.with_suffix(".tmp")
        temp.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
        temp.replace(out)
    print("ASR clips:", len(info["results"]))
