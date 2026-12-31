"""Execute the actual Base admission guards, without loading any weights into HBM."""

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

from check_env import LOCAL, OMNI, save


def probe():
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.models.magi2.pipeline import Magi2VideoPipeline
    from vllm_omni.errors import OmniClientError

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert (
        subprocess.check_output(
            ["git", "-C", str(LOCAL / "repos/vllm-omni"), "rev-parse", "HEAD"], text=True
        ).strip()
        == OMNI
    )
    rows = []
    for b in (2, 4, 8):
        cfg = OmniDiffusionConfig(
            model=str(LOCAL / "stage/ckpt"),
            model_class_name="Magi2VideoPipeline",
            max_num_seqs=b,
            step_execution=True,
            enforce_eager=True,
            parallel_config=DiffusionParallelConfig(
                tensor_parallel_size=1,
                sequence_parallel_size=4,
                ulysses_degree=4,
                text_encoder_tp_size=4,
                vae_patch_parallel_size=4,
            ),
        )
        for name, fn, arg, message in (
            ("init_step", Magi2VideoPipeline, cfg, "single request"),
            ("forward", Magi2VideoPipeline.forward, SimpleNamespace(num_reqs=b), "one request"),
            (
                "denoise_step",
                Magi2VideoPipeline.denoise_step,
                SimpleNamespace(states=[None] * b),
                "one active step",
            ),
        ):
            try:
                if name == "init_step":
                    fn(arg)
                else:
                    # Both guards run before any access to self or to accelerator state.
                    fn(None, arg)
            except (ValueError, OmniClientError) as exc:
                if message not in str(exc):
                    raise
                rows.append({"b": b, "method": name, "error": type(exc).__name__, "message": str(exc)})
            else:
                raise AssertionError(f"{name} unexpectedly admitted {b}")
    save(
        Path(os.environ["TRACK_C"]) / "omni_guard.json",
        {
            "revision": OMNI,
            "probe": "CPU, real entry guards; no accelerator inference",
            "rows": rows,
        },
    )
    print("OMNI_GUARDS", len(rows))


if __name__ == "__main__":
    probe()
