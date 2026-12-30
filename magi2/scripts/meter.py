import json
import os
import subprocess
import threading
import time
import psutil
import pynvml as nv

FFPROBE = "/data/vchrono_magi2/bin/ffprobe"


class GpuMeter:
    def __init__(self, gpu_ids, track_pids=None, interval=0.1):
        self.gpu_ids = list(gpu_ids)
        self.track_pids = list(track_pids) if track_pids else [os.getpid()]
        self.interval = interval
        self.rows = []
        self._stop = threading.Event()
        nv.nvmlInit()
        self.handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in self.gpu_ids]
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        next_at = time.monotonic()
        while not self._stop.is_set():
            ts = time.time()
            used_mib = [nv.nvmlDeviceGetMemoryInfo(h).used / (1024 * 1024) for h in self.handles]
            watts = [nv.nvmlDeviceGetPowerUsage(h) / 1000.0 for h in self.handles]
            util = [nv.nvmlDeviceGetUtilizationRates(h).gpu for h in self.handles]
            seen = set()
            rss_bytes = 0
            for pid in self.track_pids:
                try:
                    p = psutil.Process(pid)
                    for proc in [p, *p.children(recursive=True)]:
                        if proc.pid not in seen:
                            seen.add(proc.pid)
                            try:
                                rss_bytes += proc.memory_info().rss
                            except psutil.NoSuchProcess:
                                pass
                except psutil.NoSuchProcess:
                    pass
            self.rows.append((ts, used_mib, watts, util, rss_bytes))
            next_at += self.interval
            self._stop.wait(max(0.0, next_at - time.monotonic()))

    def finish(self):
        self._stop.set()
        self._t.join(timeout=5.0)
        try:
            nv.nvmlShutdown()
        except Exception:
            pass
        if not self.rows:
            return {}
        n = len(self.gpu_ids)
        per_gpu_peak_gib = [round(max(r[1][i] for r in self.rows) / 1024.0, 3) for i in range(n)]
        per_gpu_mean_w = [round(sum(r[2][i] for r in self.rows) / len(self.rows), 1) for i in range(n)]
        per_gpu_mean_util = [round(sum(r[3][i] for r in self.rows) / len(self.rows), 1) for i in range(n)]
        peak_rss_gib = round(max(r[4] for r in self.rows) / (1024**3), 2)
        return {
            "samples": len(self.rows),
            "peak_vram_gib": max(per_gpu_peak_gib),
            "per_gpu_peak_vram_gib": per_gpu_peak_gib,
            "mean_power_w_per_gpu": round(sum(per_gpu_mean_w) / n, 1),
            "total_mean_power_w": round(sum(per_gpu_mean_w), 1),
            "mean_gpu_util_pct": round(sum(per_gpu_mean_util) / n, 1),
            "peak_rss_gib": peak_rss_gib,
        }


def probe_mp4(path):
    out = subprocess.check_output(
        [
            FFPROBE,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames,sample_rate,channels",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    data = json.loads(out)
    streams = data.get("streams", [])
    vid = next((s for s in streams if s.get("codec_type") == "video"), None)
    aud = next((s for s in streams if s.get("codec_type") == "audio"), None)
    assert vid is not None, f"No video stream in {path}"
    assert aud is not None, f"No audio stream in {path}"
    return {
        "file_size_mb": round(os.path.getsize(path) / (1024 * 1024), 3),
        "video": vid,
        "audio": aud,
    }
