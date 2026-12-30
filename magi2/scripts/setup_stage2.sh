#!/usr/bin/env bash
set -euo pipefail
export UV_CACHE_DIR=/data/vchrono_magi2/tmp/uv
export UV_LINK_MODE=copy

echo "[1/4] Installing isolated Sol-Attn 0.5.0 with LSE patch..."
rm -rf /data/vchrono_magi2/sol_attn_lse
mkdir -p /data/vchrono_magi2/sol_attn_lse
uv pip install --python /tmp/vchrono/sg/bin/python --no-deps --target /data/vchrono_magi2/sol_attn_lse /data/vchrono_magi2/repos/Sana/techniques/sparse_backends
/tmp/vchrono/sg/bin/python - <<'PY'
import hashlib
from pathlib import Path
path = Path("/data/vchrono_magi2/sol_attn_lse/sol_attn/interface.py")
src = path.read_bytes()
print("sol orig sha256:", hashlib.sha256(src).hexdigest())
assert hashlib.sha256(src).hexdigest() == "2d7cd74f7528f883cb41c23b3ac6a1f6b7a2ae82eafdef10c198f335af66c378"
upd = src.replace(b"    return output\n", b"    return output, lse\n", 1)
assert hashlib.sha256(upd).hexdigest() == "d4781c3a4e7c05e8f9248e32eddc2d76f82bef098a19cd37df5457485dca513c"
path.write_bytes(upd)
print("sol patched OK!")
PY

echo "[2/4] Creating Official MAGI-2 venv (/tmp/vchrono/magi2_off)..."
rm -rf /tmp/vchrono/magi2_off
uv venv --system-site-packages --python /opt/conda/envs/torch-base/bin/python /tmp/vchrono/magi2_off
uv pip install --python /tmp/vchrono/magi2_off/bin/python --no-deps "transformers==5.17.0" "diffusers==0.38.0" "imageio==2.37.3" imageio-ffmpeg soundfile "pydantic==2.12.2" einops safetensors openai nvidia-ml-py psutil huggingface-hub tokenizers

echo "[3/4] Symlinking ffmpeg/ffprobe into /data/vchrono_magi2/bin..."
FFMPEG_BIN=$(/tmp/vchrono/sg/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
ln -sf "$FFMPEG_BIN" /data/vchrono_magi2/bin/ffmpeg
chmod +x /data/vchrono_magi2/bin/ffprobe

echo "[4/4] Quick package probes..."
/tmp/vchrono/magi2_off/bin/python -c "import torch, flash_attn, transformers, diffusers, soundfile; print('official_env OK:', torch.__version__, flash_attn.__version__, transformers.__version__, diffusers.__version__)"
PYTHONPATH=/data/vchrono_magi2/sol_attn_lse /tmp/vchrono/sg/bin/python -c "import sol_attn; print('sg sol_attn OK:', sol_attn.__file__)"
PYTHONPATH=/data/vchrono_magi2/repos/sglang/python /tmp/vchrono/sg/bin/python -c "import torch; from sglang.multimodal_gen.runtime.platforms.cuda import CudaPlatform; print('sg cuda fa backend:', CudaPlatform.get_attn_backend_cls_str('fa', 128, torch.bfloat16))" 2>&1 || true
/tmp/vchrono/vllm_omni/bin/python -c "import importlib.util; print('om extras:', {k: bool(importlib.util.find_spec(k)) for k in ['cache_dit', 'soundfile', 'imageio_ffmpeg', 'pynvml', 'psutil']})"
echo "STAGE2_ALL_DONE"
