"""vLLM-Omni resident MAGI-2 with real FlashInfer expert and Sol invocation counters."""

from contextlib import contextmanager
from importlib import import_module
from inspect import signature
from unittest.mock import patch

import torch
from flashinfer.fused_moe.multi_head_latent_moe import (
    prepare_multi_head_latent_moe_weights,
)
from vllm.config import LoadConfig, set_current_vllm_config
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.magi2.layers.cuda import approx_attention
from vllm_omni.diffusion.models.magi2.layers.cuda.flashinfer_moe import (
    FlashInferExperts,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.platforms import current_omni_platform

from measure import WORK


def tile_bf16(banks, limit, counts):
    """Token slices *inside* each local BF16 bank, after Ulysses/EP transport.

    The pinned API specifies BF16 batch invariance. Never apply this to
    NVFP4 (its input gain depends on the batch) or to MXFP8.
    """
    check = {}
    for bank in banks:
        assert bank.packed.quantization == "bf16"

        def run(x, packed, bias, native=bank._run, **kwargs):
            def split(n):
                return torch.cat(
                    [native(part, packed, bias, **kwargs) for part in x.split(n)], dim=0
                )

            if not check:
                # One real layer of the untimed warmup. No data-dependent
                # branching on any of the measured 16-step requests.
                size = min(limit, x.size(0) // 2)
                y = native(x, packed, bias, **kwargs)
                z = split(size)
                diff = int((y.view(torch.int16) != z.view(torch.int16)).sum())
                check.update(elements=y.numel(), split_rows=size, different_bf16=diff)
                assert diff == 0 and torch.isfinite(y).all()
                return y
            # Preserve the original 5 s and 10 s measurements unmodified.
            if x.size(0) <= 262144:
                return native(x, packed, bias, **kwargs)
            counts["fi_tiles"] += (x.size(0) + limit - 1) // limit
            return split(limit)

        bank._run = run
    return check


@contextmanager
def loaded(profile, rank, device, times, counts, facts, text):
    assert "quantization" in signature(prepare_multi_head_latent_moe_weights).parameters
    assert profile["n"] == 8
    parallel = DiffusionParallelConfig(
        sequence_parallel_size=8,
        ulysses_degree=8,
        tensor_parallel_size=1,
        text_encoder_tp_size=8,
        vae_patch_parallel_size=8,
        vae_parallel_mode="tile",
    )
    args = {}
    if profile["sol"]:
        args["diffusion_attention_config"] = {
            "per_role": {"self": {"backend": "SOL_ATTN"}}
        }
    config = OmniDiffusionConfig(
        model=str(WORK / "ckpt"),
        model_class_name="Magi2VideoPipeline",
        num_gpus=8,
        dtype=torch.bfloat16,
        parallel_config=parallel,
        enforce_eager=True,
        vae_use_tiling=True,
        moe_backend=profile["moe_backend"],
        quantization_config=profile["quantization"],
        **args,
    )
    vc = create_diffusion_vllm_config(device, config)
    current_omni_platform.init_diffusion_worker_vllm_config(vc)
    sol = approx_attention.sol_attention

    def counted_sol(*a, **kw):
        result = sol(*a, **kw)
        counts["sol"] += 1
        return result

    with (
        set_forward_context(vllm_config=vc, omni_diffusion_config=config),
        set_current_vllm_config(vc),
        patch.object(approx_attention, "sol_attention", counted_sol),
    ):
        init_distributed_environment(
            world_size=8,
            rank=rank,
            local_rank=rank,
            distributed_init_method="env://",
            backend="nccl",
        )
        initialize_model_parallel(
            data_parallel_size=1,
            sequence_parallel_size=8,
            tensor_parallel_size=1,
            ulysses_degree=8,
        )
        model = DiffusersPipelineLoader(LoadConfig(), config).load_model(
            load_device="cuda", device=device
        )
        assert model._moe_precision == profile["precision"]
        banks = [
            m for m in model.transformer.modules() if isinstance(m, FlashInferExperts)
        ]
        assert len(banks) == 36, len(banks)

        def expert_hook(*args):
            counts["flashinfer"] += 1

        for bank in banks:
            assert bank.packed.quantization == profile["precision"]
            bank.register_forward_hook(expert_hook)
        tile = profile.get("fi_tile_tokens", 0)
        verification = tile_bf16(banks, tile, counts) if tile else None
        for method, key in [
            ("_shared_conditions", "encode_s"),
            ("_denoise", "denoise_s"),
            ("_decode_outputs", "decode_s"),
        ]:
            times.bind(model, method, key)

        @torch.inference_mode()
        def generate(j):
            facts.update(
                banks=len(banks),
                precision=model._moe_precision,
                flashinfer_api=import_module("flashinfer").__version__,
                sequence_degree=model._sequence_parallel_size,
                parallel_world=model._parallel_group.world_size,
            )
            params = OmniDiffusionSamplingParams(
                seed=j["seed"],
                width=1280,
                height=720,
                frame_rate=25,
                num_inference_steps=j["steps"],
                extra_args={
                    "seconds": j["seconds"],
                    "aspect_ratio": "16:9",
                    "resolution": "720p",
                },
            )
            req = OmniDiffusionRequest(
                request_id=j["id"],
                sampling_params=params,
                prompt={"prompt": text(j), "multi_modal_data": {}},
            )
            result = model(DiffusionRequestBatch([req]))
            assert counts["flashinfer"] > 0, "FlashInfer not executed"
            if tile:
                facts.update(fi_tile_tokens=tile, warm_check=dict(verification))
            if rank == 0:
                payload = result.output["payload"]
                return payload["video"], payload["audio"]
            return None

        yield generate
