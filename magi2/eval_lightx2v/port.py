"""Generate a private SM100 tree. No modification of the stock checkout or GPU identity."""

import argparse
import hashlib
import shutil
from pathlib import Path

from experiment import LIGHT, WORK, save


def edits(rel, changes):
    src = LIGHT / rel
    text = src.read_text()
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError(f"not the pinned source: {rel}: {before!r}")
        text = text.replace(before, after)
    compile(text, str(src), "exec")
    return text


def build(dst):
    # Attention still enters through MAGI-2's fused QK normalization/RoPE/SP and output gate.
    # The SM90 consumer uses WGMMA. Import a distinct consumer for this tree only.
    magi = "lightx2v/models/networks/magi2/"
    items = {
        "lightx2v/models/runners/magi2/config.py": [
            (
                '"sage_attn2_sparse" and seq_p_size != 8:',
                '"sage_attn2_sparse" and seq_p_size not in (4, 8):',
            ),
            (
                "requires parallel.seq_p_size=8",
                "port requires parallel.seq_p_size=4 or 8",
            ),
        ],
        magi + "infer/transformer_infer.py": [
            (
                'if self.attn_type in ("sage_attn2", "sage_attn2_triton"):\n            get_magi2_sage_attn2()',
                'if self.attn_type == "sage_attn2":\n            get_magi2_sage_attn2()',
            ),
            ("self.sp_size != 8", "self.sp_size not in (4, 8)"),
            (
                (
                    "or torch.cuda.get_device_capability() != (9, 0)\n"
                    "                or torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 132"
                ),
                "or torch.cuda.get_device_capability() != (10, 0)",
            ),
            ("requires a 132-SM Hopper GPU and SP=8", "port requires SM100 and SP=4/8"),
        ],
        magi + "kernels.py": [
            (
                '_flash_with_sinks = select_kernel(_run_fa_with_sinks, "flash_with_sinks")',
                "from sm100 import fa4 as _flash_with_sinks, run_sage as _run_sage_with_sinks",
            ),
            (
                "from lightx2v_kernel.nvidia.triton.sage_attn2_sparse import sage_attn2_sparse",
                "from sm100 import sparse_sage as sage_attn2_sparse",
            ),
        ],
        "lightx2v_kernel/nvidia/triton/sage_attn2/balance.py": [
            # 3 CTAs of 64 rows per head, 8 heads. Transfer units stay on Q192 boundaries.
            (
                (
                    "    # 8 heads x 33 blocks = 2 waves on 132 SMs.\n"
                    "    pairs, rem = divmod((tokens + 191) // 192, 33)\n"
                    "    return 2 * pairs + rem / 16"
                ),
                "    return math.ceil(tokens / 192) * 24 / torch.cuda.get_device_properties().multi_processor_count",
            ),
            (
                "(33 * (count // 2) + 16 * (count % 2)) * 192",
                "round(count * torch.cuda.get_device_properties().multi_processor_count / 24) * 192",
            ),
        ],
    }
    changes = {rel: edits(rel, ops) for rel, ops in items.items()}
    assert not dst.exists() and not dst.resolve().is_relative_to(LIGHT)
    dst.mkdir(parents=True)
    for name in (
        "lightx2v",
        "lightx2v_platform",
        "lightx2v_kernel",
        "configs",
        "scripts",
    ):
        shutil.copytree(
            LIGHT / name,
            dst / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.pyc"),
        )
    hashes = {}
    for rel, text in changes.items():
        (dst / rel).write_text(text)
        hashes[rel] = {
            k: hashlib.sha256((tree / rel).read_bytes()).hexdigest()
            for k, tree in (("stock", LIGHT), ("adapted", dst))
        }
    save(dst / "patch.json", hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", nargs="?", type=Path, default=WORK / "sm100")
    build(parser.parse_args().dest)
