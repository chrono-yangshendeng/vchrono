"""Generate *separate* opt-in trees. Never spoof torch's reported capability."""

import hashlib
import json
import shutil
import sys
from pathlib import Path


def edit(root, file, before, after, count=1):
    p = root / file
    s = p.read_text()
    if s.count(before) != count:
        raise ValueError(f"Unexpected source: {file}: {before!r}")
    p.write_text(s.replace(before, after))


def build(src, target, wide, chunk=65536):
    assert chunk in (32768, 65536)
    shutil.copytree(
        src, target, ignore=shutil.ignore_patterns(".git", "__pycache__", "ckpt")
    )
    backend = "inference/backends/__init__.py"
    protect = "magi_sparse/protect/__init__.py"
    kernels = "rba_magi2/kernels/"
    for file, before, after in [
        (
            backend,
            "get_device_capability(dev) != (10, 3)",
            "get_device_capability(dev) not in ((10, 0), (10, 3))",
        ),
        (
            backend,
            "get_device_capability(self.device) == (10, 3)",
            "get_device_capability(self.device) in ((10, 0), (10, 3))",
        ),
        (
            protect,
            "capability == (10, 3) and world",
            "capability in ((10, 0), (10, 3)) and world",
        ),
        (
            "magi_sparse/protect/neon_long.py",
            "get_device_capability()==(10,3)",
            "get_device_capability() in ((10,0),(10,3))",
        ),
        (
            kernels + "mhc9_exact.py",
            "get_device_capability(s.device) == (10, 3)",
            "get_device_capability(s.device) in ((10, 0), (10, 3))",
        ),
    ]:
        edit(target, file, before, after)
    for name in ("ap_router", "ap_gatedirect", "neon_shared"):
        edit(
            target,
            kernels + name + ".py",
            "get_device_capability(x.device)!=(10,3)",
            "get_device_capability(x.device) not in ((10,0),(10,3))",
        )

    # Matched long Neon for H and P. Without it, s8_scope('off') does not
    # allocate a long exchange, so requesting v5 alone moves no queries.
    edit(
        target,
        protect,
        "with cache_cm, activate(owner.model, seq, spec) as stats:",
        "with _neon(owner, seq, prealloc_buffer=fa4_rebalancer is not None) as impl, "
        "cache_cm, activate(owner.model, seq, spec) as stats:",
    )
    edit(
        target,
        protect,
        "            yield stats\n        return",
        "            yield stats\n            stats['neon_long_calls'] = impl.n if impl else 0\n        return",
    )
    # No Neon MoE at very short or very long lengths. Allocate only the
    # symmetric FA4 scratch; do not relax Neon MoE's int32 indexing bounds.
    edit(
        target,
        protect,
        "        yield None\n        return",
        """        import torch
        from .neon_long import LongBuffer
        if prealloc_buffer and not 8192 <= rows <= 12288:
            owner._b1_exchange = LongBuffer(torch.empty(1, device=owner.device, dtype=torch.bfloat16), rows)
        try:
            yield None
        finally:
            owner._b1_exchange = None
        return""",
    )
    edit(
        target,
        backend,
        "    def _get_exchange(self):",
        """    def _get_exchange(self):
        if getattr(self, "_b1_exchange", None) is not None:
            return self._b1_exchange""",
    )
    # Slot indexing in fast._combine uses int32. Keep local row order and
    # all experts, split only the large EP-routed input, not attention.
    edit(
        target,
        kernels + "ap_gatedirect.py",
        "        w=self.W_gate_up",
        f"""        if s*h*8*d >= 2**31:
            block = {chunk}
            return torch.cat([experts(self,x[i:i+block],probs[:,i:i+block].contiguous(),
                                      ids[:,i:i+block].contiguous())
                              for i in range(0,s,block)],0)
        w=self.W_gate_up""",
    )
    if wide:
        # KKT tie key is code * 4096 + column; 4096 columns is the last
        # collision-free power of two. Do not present this as stock Protect.
        edit(target, protect, "seq.valid <= 2048 * 128", "seq.valid <= 4096 * 128")
        edit(target, "magi_sparse/protect/runtime_kkt.py", "k<=nk<=2048", "k<=nk<=4096")
    changed = {
        str(p.relative_to(target)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in target.rglob("*.py")
        if p.read_bytes() != (src / p.relative_to(target)).read_bytes()
    }
    print(target.name, json.dumps(changed, sort_keys=True))


def tile(target):
    """Bound the transient expert activation, keeping original dispatch and top-k merge."""
    file = "magi_sparse/protect/neon_long.py"
    edit(
        target,
        file,
        "def bounds(valid):",
        """def tiled_experts(xs, ids, e):
    # Global route already computed. Each chunk generates a compact bucket
    # inverse; relocate that inverse into the combined output for _reduce_send.
    size = xs.shape[0]
    out = xs.new_empty((size * 16, 512))
    inv = torch.empty_like(ids)
    for start in range(0, size, 65536):
        stop = min(start + 65536, size)
        inputs, ends, local = neon_seg.bucket(xs[start:stop], ids[:,start:stop].contiguous(), 2, 1024, 8)
        layout = neon_tile.make_map(ends, inputs.size(0))
        hidden = neon_tile.project(inputs, e.W_gate_up, ends, layout, True, 256, 128, 2, 8, 2)
        del inputs
        out[start*16:stop*16].copy_(grouped_mm(hidden, e.W_down.mT, offs=ends))
        inv[:,start:stop].copy_(local.add_(start*16))
        del hidden
    return out, inv

def bounds(valid):""",
    )
    edit(
        target,
        file,
        "        if self.probe is None and quack_available(xs.device):",
        """        tiled = xs.shape[0] > 163840 and os.getenv("B1_TILED", "1") == "1"
        if tiled:
            out,inv = tiled_experts(xs, ids, e)
        elif self.probe is None and quack_available(xs.device):""",
    )
    edit(
        target,
        file,
        "        out=grouped_mm(hidden,e.W_down.mT,offs=ends)\n        del hidden",
        "        if not tiled:\n            out=grouped_mm(hidden,e.W_down.mT,offs=ends)\n            del hidden",
    )


def hopper(src, target):
    shutil.copytree(
        src, target, ignore=shutil.ignore_patterns(".git", "__pycache__", "ckpt")
    )
    # The ARM image has FA4, not the FA2 top-level API. Keep the original
    # cuDNN-first path. Count calls to the fallback in worker.py.
    edit(
        target,
        "inference/backends/hopper/magi2.py",
        "from flash_attn import flash_attn_func",
        """try:
    from flash_attn import flash_attn_func
except ImportError:
    from flash_attn.cute.interface import flash_attn_func as _fa4
    def flash_attn_func(q, k, v, *, softmax_scale, return_attn_probs):
        assert return_attn_probs
        out, lse = _fa4(q, k, v, softmax_scale=softmax_scale, return_lse=True)
        return out, lse, None""",
    )


if __name__ == "__main__":
    work = Path(sys.argv[1])
    ports = ["hopper", "sm100", "sm100-wide", "sm100-32k", "sm100-wide-32k"]
    for name in sys.argv[2:] or ports:
        assert name in ports
        src = work / "upstream"
        if name == "hopper":
            hopper(src, work / name)
        else:
            build(
                src,
                work / name,
                "-wide" in name,
                32768 if name.endswith("-32k") else 65536,
            )
            tile(work / name)
