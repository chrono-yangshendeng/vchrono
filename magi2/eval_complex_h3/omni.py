"""Worker for MAGI-2 BF16 only. Use run.py M; it owns the process group."""

import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from vllm.config import LoadConfig, set_current_vllm_config
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.offloader import enable_offload_backend
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.platforms import current_omni_platform

from experiment import ROOT, inputs, plan, profile
from run import BIN, LOCAL, MEDIA, RAW, Meter, clock, record, save, utc


def mux(video, audio, file):
    with tempfile.TemporaryDirectory(dir=LOCAL / "tmp") as folder:
        wav = Path(folder) / "in.wav"
        sf.write(wav, audio, 44100)
        out = Path(folder) / "out.mp4"
        subprocess.run(
            [
                str(BIN / "ffmpeg"),
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1280x720",
                "-r",
                "25",
                "-i",
                "pipe:",
                "-i",
                str(wav),
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "fast",
                "-bf",
                "0",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                str(out),
            ],
            input=np.ascontiguousarray(video).tobytes(),
            check=True,
        )
        end = clock()
        file.write_bytes(out.read_bytes())
        return end


def batch(j):
    extra = {"seconds": j["seconds"] if j else 2, "aspect_ratio": "16:9", "resolution": "720p"}
    prompt = inputs(j) if j else "A bicycle mechanic turns a front wheel. Soft chain ticks."
    media = {}
    if j and j["image"]:
        media["image"] = [str(ROOT / j["image"])]
        extra["first_frame"] = 0
    sp = OmniDiffusionSamplingParams(
        seed=j["seed"] if j else 11,
        width=1280,
        height=720,
        frame_rate=25,
        num_inference_steps=16 if j else 2,
        extra_args=extra,
    )
    req = OmniDiffusionRequest(
        request_id=j["id"] if j else "warm",
        sampling_params=sp,
        prompt={"prompt": prompt, "multi_modal_data": media},
    )
    return DiffusionRequestBatch([req])


def main():
    rank = int(os.environ["LOCAL_RANK"])
    ids = os.environ["EVAL_IDS"].split(",")
    jobs = [j for j in plan() if j["id"] in ids and j["group"] == "M"]
    assert len(ids) == len(jobs) > 0
    c = profile("M")
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    config = OmniDiffusionConfig(
        model=str(LOCAL / "ckpt"),
        num_gpus=4,
        dtype=torch.bfloat16,
        parallel_config=DiffusionParallelConfig(**c["parallel"]),
        **c["pipeline"],
    )
    vc = create_diffusion_vllm_config(device, config)
    current_omni_platform.init_diffusion_worker_vllm_config(vc)
    with set_forward_context(vllm_config=vc, omni_diffusion_config=config), set_current_vllm_config(vc):
        init_distributed_environment(
            world_size=4, rank=rank, local_rank=rank, distributed_init_method="env://", backend="nccl"
        )
        backend = None
        meter = Meter(4) if rank == 0 else None
        try:
            begun = clock()
            initialize_model_parallel(
                data_parallel_size=1, sequence_parallel_size=4, tensor_parallel_size=1, ulysses_degree=4
            )
            model = DiffusersPipelineLoader(LoadConfig(), config).load_model(
                load_device="cpu", device=device
            )
            model, backend = enable_offload_backend(config, model, device=device)
            loaded = clock()
            if rank == 0:
                print(utc(), "DLO", str(model._offload_plan)[:480], flush=True)
            for j in [None, *jobs]:
                b = batch(j)
                dist.barrier(device_ids=[rank])
                if rank == 0:
                    print(utc(), "timing", j["id"] if j else "warm", flush=True)
                stamp, start = utc(), clock()
                with torch.inference_mode():
                    result = model(b)
                torch.accelerator.synchronize()
                generated = clock()
                if rank == 0:
                    if j is None:
                        init = "init_M_" + str(int(time.time()))
                        save(
                            RAW / (init + ".json"),
                            {
                                "load_s": loaded - begun,
                                "warm_s": generated - start,
                                "warm": {"seconds": 2, "steps": 2, "seed": 11},
                                "nvml": meter.export(init, begun, generated),
                            },
                        )
                    else:
                        payload = result.output["payload"]
                        file = MEDIA / (j["id"] + ".part.mp4")
                        end = mux(payload["video"], payload["audio"], file)
                        record(
                            j,
                            meter,
                            start,
                            end,
                            stamp,
                            file,
                            {
                                "boundary": "synchronized forward through local MP4 mux; excludes shared copy",
                                "initialization": init,
                                "pipeline_s": generated - start,
                                "mux_s": end - generated,
                                "generated_frames": len(payload["video"]),
                                "generated_samples": len(payload["audio"]),
                            },
                        )
                        del payload
                del result, b
                dist.barrier(device_ids=[rank])
        finally:
            if meter:
                meter.finish()
            if backend is not None:
                backend.shutdown()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
