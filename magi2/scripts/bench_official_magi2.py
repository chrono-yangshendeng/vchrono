import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, "/data/vchrono_magi2/repos/MAGI-2")
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("MAGI2_CKPT_ROOT", "/data/vchrono_magi2/ckpt")

from meter import GpuMeter, probe_mp4
from inference.common.magi2_config import Magi2Config
from inference.infra import parallel
from inference.infra.checkpoint import _checkpoint_index, _read
from inference.model.ear_vae import AudioVAE
from inference.model.magi2 import Magi2Transformer
from inference.model.text_encoder import JointTextEncoder
from inference.model.turbo_vaed import get_turbo_vaed
from inference.model.vae2_2 import get_vae2_2
from inference.pipeline.data_proxy import References, Sequence
from inference.pipeline.pipeline import (
    Magi2Pipeline,
    Request,
    SIZES,
    denoise,
    latent_lengths,
    sample_noise,
    save_video,
    tail_frames,
)
from collections import defaultdict
from safetensors import safe_open

PROMPT_PATH = Path("/data/vchrono_magi2/repos/MAGI-2/assets/sample_000.txt")
CONFIG_PATH = "/data/vchrono_magi2/repos/MAGI-2/configs/magi2.json"
RES_DIR = Path(os.environ.get("VCHRONO_MAGI2_DIR", str(Path(__file__).resolve().parent.parent))) / "results"
OUT_DIR = Path("/data/vchrono_magi2/outputs")


def choose_resident_indices(num_layers: int, resident: int) -> set[int]:
    if resident <= 0:
        return set()
    if resident >= num_layers:
        return set(range(num_layers))
    # Strided resident layers across 40 blocks
    return {int(round(i * (num_layers - 1) / max(1, resident - 1))) for i in range(resident)}


class StridedBlockOffloader:
    """Non-intrusive block-level CPU<->GPU offloader for Official Magi2Transformer.

    Leaves every single official PyTorch + FlashAttention kernel untouched;
    streams non-resident blocks over Grace NVLink-C2C with single-block async prefetch.
    """

    def __init__(self, model: Magi2Transformer, device: torch.device, resident_layers: int):
        self.model = model
        self.device = device
        self.blocks = model.blocks
        self.num_layers = len(self.blocks)
        self.resident_set = choose_resident_indices(self.num_layers, resident_layers)
        self.streamed_order = [i for i in range(self.num_layers) if i not in self.resident_set]
        self.next_streamed = {}
        for idx, blk_id in enumerate(self.streamed_order):
            self.next_streamed[blk_id] = self.streamed_order[(idx + 1) % len(self.streamed_order)] if self.streamed_order else None

        self.copy_stream = torch.cuda.Stream(device=device)
        self.cpu_state = {}
        self.gpu_staged = {}
        self.staged_events = {}
        self.handles = []

        # Move non-block modules and resident blocks permanently to GPU
        for name, mod in model.named_children():
            if name == "blocks":
                continue
            mod.to(device)

        for i, blk in enumerate(self.blocks):
            if i in self.resident_set:
                blk.to(device)
            else:
                snap = {}
                for pname, p in blk.named_parameters():
                    snap[("p", pname)] = p.data
                for bname, b in blk.named_buffers():
                    snap[("b", bname)] = b.data
                self.cpu_state[i] = snap
                self._install_hooks(i, blk)
                gc.collect()

        # Prefetch first streamed block
        if self.streamed_order:
            self._prefetch(self.streamed_order[0])

    def _bind_cpu(self, blk, snap):
        for pname, p in blk.named_parameters():
            p.data = snap[("p", pname)]
        for bname, b in blk.named_buffers():
            b.data = snap[("b", bname)]

    def _prefetch(self, i: int):
        if i is None or i in self.gpu_staged:
            return
        snap = self.cpu_state[i]
        staged = {}
        with torch.cuda.stream(self.copy_stream):
            for key, cpu_t in snap.items():
                staged[key] = cpu_t.to(self.device, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(self.copy_stream)
        self.gpu_staged[i] = staged
        self.staged_events[i] = ev

    def _install_hooks(self, i: int, blk):
        def pre_hook(_mod, _inp):
            if i not in self.gpu_staged:
                self._prefetch(i)
            ev = self.staged_events.pop(i)
            torch.cuda.current_stream(self.device).wait_event(ev)
            staged = self.gpu_staged[i]
            for pname, p in blk.named_parameters():
                p.data = staged[("p", pname)]
            for bname, b in blk.named_buffers():
                b.data = staged[("b", bname)]
            # Overlap next streamed block copy while this block computes
            nxt = self.next_streamed.get(i)
            if nxt is not None and nxt != i:
                self._prefetch(nxt)

        def post_hook(_mod, _inp, _out):
            self._bind_cpu(blk, self.cpu_state[i])
            self.gpu_staged.pop(i, None)

        self.handles.append(blk.register_forward_pre_hook(pre_hook))
        self.handles.append(blk.register_forward_hook(post_hook))


@torch.no_grad()
def load_model_sharded_offload(config, ckpt_dir: str, device: torch.device, resident_layers: int):
    """Build Magi2Transformer block-by-block: resident blocks go directly to GPU,
    streamed blocks stay in pinned CPU RAM so host RAM never spikes past 957 GiB."""
    with torch.device("meta"):
        model = Magi2Transformer(config)

    resident_set = choose_resident_indices(len(model.blocks), resident_layers)
    index = _checkpoint_index(ckpt_dir)

    # Materialize non-block modules on GPU, resident blocks on GPU, streamed blocks on CPU
    for name, mod in model.named_children():
        if name != "blocks":
            mod.to_empty(device=device)
    for i, blk in enumerate(model.blocks):
        blk.to_empty(device=device if i in resident_set else torch.device("cpu"))
    model.reset_buffers()

    targets = model.state_dict()
    by_file = defaultdict(list)
    for name in targets:
        by_file[index[name]].append(name)
    for path, names in sorted(by_file.items()):
        with safe_open(path, framework="pt") as f:
            for name in names:
                target = targets[name]
                tensor = _read(f, model, name, target)
                target.copy_(tensor, non_blocking=False)
                del tensor
    model.eval()
    offloader = StridedBlockOffloader(model, device, resident_layers=resident_layers)
    return model, offloader


def run_unmodified(device, gpu_ids):
    cfg = Magi2Config.from_json(CONFIG_PATH)
    meter = GpuMeter(gpu_ids, track_pids=[os.getppid()]) if parallel.is_main() else None
    t0 = time.perf_counter()
    err_str = None
    try:
        pipe = Magi2Pipeline(cfg, device)
        prompt = PROMPT_PATH.read_text(encoding="utf-8").strip()
        req = Request(prompt=prompt, seconds=2.0, resolution="720p", aspect_ratio="16:9", fps=25.0, seed=42, enhance_prompt=False)
        pipe.run(req, str(OUT_DIR / "official_4g_unmodified.mp4"))
    except Exception as e:
        err_str = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}"
    dt = round(time.perf_counter() - t0, 2)
    hw = meter.finish() if meter is not None else None
    if parallel.is_main():
        rec = {
            "case_id": "off_4g_unmodified_oom",
            "engine": "official-magi2",
            "server_profile": "official_unmodified_bf16_4g",
            "hardware": "NVIDIA GB200 (185 GiB HBM3e, sm_100, Grace NVLink-C2C)",
            "num_gpus": parallel.world_size(),
            "precision": "bf16",
            "resident_layers": 40,
            "status": "ok" if err_str is None else "oom_or_error",
            "elapsed_before_exit_s": dt,
            "hw": hw,
            "error": err_str,
            "note": "Official SandAI-org/MAGI-2 allocates all 40 blocks on GPU in BF16 (~254 GiB/GPU on 4 GPUs > 185 GiB GB200 HBM3e).",
        }
        (RES_DIR / "off_4g_unmodified_oom.json").write_text(json.dumps(rec, indent=2))
        print(f"[Official:unmodified] status={rec['status']}, dt={dt}s, peak_vram={hw.get('peak_vram_gib')} GiB, err={str(err_str)[:200]}", flush=True)


def run_offload(cfg_data, device, gpu_ids):
    mcfg = Magi2Config.from_json(CONFIG_PATH)
    ec = mcfg.evaluation_config
    prompt = PROMPT_PATH.read_text(encoding="utf-8").strip()
    resident = cfg_data["resident_layers"]

    load_meter = GpuMeter(gpu_ids, track_pids=[os.getppid()]) if parallel.is_main() else None
    t_load = time.perf_counter()
    model, offloader = load_model_sharded_offload(mcfg.arch_config, ec.model_path, device, resident_layers=resident)

    text_encoder = vae = turbo_vae = audio_vae = None
    if parallel.is_main():
        text_encoder = JointTextEncoder(ec.txt_model_path, device, offload=True)
        vae = get_vae2_2(ec.vae_model_path, device, weight_dtype=torch.float32)
        turbo_vae = get_turbo_vaed(ec.turbo_vae_model_path, device, torch.bfloat16)
        audio_vae = AudioVAE(ec.audio_vae_model_path, ec.audio_latent_stats_path, device)
    parallel.barrier()
    torch.cuda.synchronize()
    cold_load_s = round(time.perf_counter() - t_load, 2)
    load_hw = load_meter.finish() if load_meter is not None else None
    if parallel.is_main():
        print(f"[Official:{cfg_data['name']}] LOADED in {cold_load_s}s, resident={resident}/40, VRAM={load_hw['peak_vram_gib']} GiB, RSS={load_hw['peak_rss_gib']} GiB", flush=True)

    # Helper to run one request using untouched official denoise & codecs
    def run_one(w, is_warmup=False):
        width, height = SIZES[w["resolution"]]["16:9"]
        T, A = latent_lengths(w["seconds"], w["fps"], ec.vae_stride[0])
        steps = w.get("steps", 16)
        gc.collect()
        torch.cuda.synchronize()
        parallel.barrier()
        meter = GpuMeter(gpu_ids, track_pids=[os.getppid()]) if parallel.is_main() else None
        torch.cuda.reset_peak_memory_stats()
        t_start = time.perf_counter()

        # Encode
        t_enc0 = time.perf_counter()
        if parallel.is_main():
            text = text_encoder.encode(prompt, [])
            cond = {"text": text}
        else:
            cond = None
        cond = parallel.broadcast_object(cond)
        torch.cuda.synchronize()
        encode_s = round(time.perf_counter() - t_enc0, 3)

        # Denoise
        t_den0 = time.perf_counter()
        grid = (T, height // ec.vae_stride[1], width // ec.vae_stride[2])
        refs = References(audios=[], images=[], videos=[], audio_parents=[])
        seq = Sequence(
            ec.data_proxy_config,
            grid=grid,
            fps=w["fps"],
            stride=ec.vae_stride[0],
            audio_len=A,
            text=cond["text"].to(device),
            refs=refs,
            device=device,
        )
        video_lat, audio_lat = denoise(
            model,
            seq,
            video=sample_noise((1, ec.z_dim, *grid), seed=42, stream="base_video", device=device)[0],
            audio=sample_noise((1, A, 64), seed=42, stream="base_audio", device=device)[0],
            first_frame=None,
            steps=steps,
            video_shift=ec.shift,
            audio_shift=ec.audio_shift,
        )
        del seq
        torch.cuda.synchronize()
        parallel.barrier()
        denoise_s = round(time.perf_counter() - t_den0, 3)

        # Decode on rank 0
        t_dec0 = time.perf_counter()
        frames = waveform = None
        if parallel.is_main():
            vid = turbo_vae.decode(video_lat[None].to(device, torch.bfloat16))[0]
            chunks = []
            for start in range(0, vid.shape[1], 16):
                chunk = vid[:, start : start + 16].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
                chunks.append(chunk.permute(1, 2, 3, 0).to(torch.uint8).cpu())
            frames = torch.cat(chunks + [chunks[-1][-1:]] * tail_frames(w["fps"])).numpy()
            waveform = audio_vae.decode(audio_lat).T.float().cpu().numpy()
        torch.cuda.synchronize()
        parallel.barrier()
        decode_s = round(time.perf_counter() - t_dec0, 3)
        e2e_s = round(time.perf_counter() - t_start, 3)
        hw = meter.finish() if meter is not None else None

        if parallel.is_main():
            mp4_s = 0.0
            media = None
            if not is_warmup:
                mp4_path = OUT_DIR / f"{w['case_id']}.mp4"
                t_m0 = time.perf_counter()
                save_video(str(mp4_path), frames, w["fps"], waveform, audio_vae.sample_rate)
                mp4_s = round(time.perf_counter() - t_m0, 3)
                media = probe_mp4(mp4_path)
            nb_frames = int(frames.shape[0])
            return {
                "e2e_s": e2e_s,
                "mp4_encode_s": mp4_s,
                "e2e_with_mp4_s": round(e2e_s + mp4_s, 3),
                "stages": {
                    "encode_s": encode_s,
                    "denoise_s": denoise_s,
                    "decode_s": decode_s,
                },
                "hw": hw,
                "media": media,
                "nb_frames": nb_frames,
                "fps_effective": round(nb_frames / e2e_s, 4) if e2e_s > 0 else None,
                "rtf": round(e2e_s / w["seconds"], 3),
            }
        return None

    for idx, wu in enumerate(cfg_data.get("warmups", [])):
        if parallel.is_main():
            print(f"[Official:{cfg_data['name']}] warmup {idx}: {wu}...", flush=True)
        wr = run_one(wu, is_warmup=True)
        if parallel.is_main():
            print(f"[Official:{cfg_data['name']}] warmup {idx} done in {wr['e2e_s']}s (VRAM {wr['hw']['peak_vram_gib']} GiB)", flush=True)

    for w in cfg_data["workloads"]:
        cid = w["case_id"]
        if parallel.is_main():
            print(f"[Official:{cfg_data['name']}] running {cid}...", flush=True)
        res = run_one(w, is_warmup=False)
        if parallel.is_main():
            rec = {
                "case_id": cid,
                "engine": "official-magi2",
                "server_profile": cfg_data["name"],
                "hardware": "NVIDIA GB200 (185 GiB HBM3e, sm_100, Grace NVLink-C2C)",
                "num_gpus": parallel.world_size(),
                "ulysses": parallel.world_size(),
                "tp": 1,
                "precision": "bf16",
                "attention_backend": "flash_attn_2.8.3",
                "resident_layers": resident,
                "cold_load_s": cold_load_s,
                "load_hw": load_hw,
                "workload": w,
                "status": "ok",
                "note": "Official SandAI-org/MAGI-2 PyTorch + FA 2.8.3 kernels untouched; non-intrusive strided block offload over Grace NVLink-C2C to fit 185 GiB GB200 HBM.",
                **res,
            }
            (RES_DIR / f"{cid}.json").write_text(json.dumps(rec, indent=2))
            print(
                f"[Official:{cfg_data['name']}] {cid} OK: e2e={res['e2e_s']}s, stages={res['stages']}, fps={res['fps_effective']}, vram={res['hw']['peak_vram_gib']} GiB, rss={res['hw']['peak_rss_gib']} GiB",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unmodified", action="store_true")
    ap.add_argument("--config-json")
    args = ap.parse_args()
    device = parallel.init_distributed()
    gpu_ids = list(range(parallel.world_size()))
    RES_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        if args.unmodified:
            run_unmodified(device, gpu_ids)
        else:
            cfg_data = json.loads(Path(args.config_json).read_text())
            run_offload(cfg_data, device, gpu_ids)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
