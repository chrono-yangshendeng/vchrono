#!/usr/bin/env bash
set -euo pipefail
CEPH="${VCHRONO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
export VCHRONO_ROOT="$CEPH"
export VCHRONO_MAGI2_DIR="${VCHRONO_MAGI2_DIR:-$CEPH/magi2}"
LOG=$VCHRONO_MAGI2_DIR/logs
SCRIPTS=$CEPH/magi2/scripts
mkdir -p "$LOG"
mkdir -p /data/vchrono_magi2/{ckpt,envs,repos,tmp,outputs,bin} /tmp/vchrono

echo "[CMP_BOOT $(date)] host=$(hostname) starting..."

DL_PID=""
if [ ! -f /data/vchrono_magi2/ckpt/manifest.json ]; then
  echo "[CMP_BOOT $(date)] downloading checkpoints to /data/vchrono_magi2/ckpt..."
  (
    export HF_HOME=/data/vchrono_magi2/tmp/hf HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DOWNLOAD_TIMEOUT=300 HF_HUB_ETAG_TIMEOUT=60
    /opt/conda/envs/torch-base/bin/python -u "$SCRIPTS/download_magi2.py" > "$LOG/download_magi2_cmp.log" 2>&1
  ) &
  DL_PID=$!
else
  echo "[CMP_BOOT $(date)] checkpoints already present!"
fi

bash "$SCRIPTS/setup_envs.sh" setup_envs_cmp > "$LOG/setup_envs_cmp.log" 2>&1

export UV_CACHE_DIR=/data/vchrono_magi2/tmp/uv UV_LINK_MODE=copy
uv pip install --python /tmp/vchrono/sg/bin/python --no-deps "flash-attn-4[cu13]==4.0.0b33" >> "$LOG/setup_envs_cmp.log" 2>&1

if [ ! -d /data/vchrono_magi2/sol_attn_lse/sol_attn ]; then
  rm -rf /data/vchrono_magi2/sol_attn_lse && mkdir -p /data/vchrono_magi2/sol_attn_lse
  uv pip install --python /tmp/vchrono/sg/bin/python --no-deps --target /data/vchrono_magi2/sol_attn_lse /data/vchrono_magi2/repos/Sana/techniques/sparse_backends >> "$LOG/setup_envs_cmp.log" 2>&1
  /tmp/vchrono/sg/bin/python -c '
import hashlib
from pathlib import Path
path = Path("/data/vchrono_magi2/sol_attn_lse/sol_attn/interface.py")
src = path.read_bytes()
assert hashlib.sha256(src).hexdigest() == "2d7cd74f7528f883cb41c23b3ac6a1f6b7a2ae82eafdef10c198f335af66c378"
upd = src.replace(b"    return output\n", b"    return output, lse\n", 1)
assert hashlib.sha256(upd).hexdigest() == "d4781c3a4e7c05e8f9248e32eddc2d76f82bef098a19cd37df5457485dca513c"
path.write_bytes(upd)
'
fi

FFMPEG_BIN=$(/tmp/vchrono/sg/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
ln -sf "$FFMPEG_BIN" /data/vchrono_magi2/bin/ffmpeg
cp -f "${FFPROBE_BIN:-$CEPH/envs/ffprobe}" /data/vchrono_magi2/bin/ffprobe
chmod +x /data/vchrono_magi2/bin/ffprobe

if [ -n "$DL_PID" ]; then
  echo "[CMP_BOOT $(date)] envs ready, waiting for checkpoint download PID=$DL_PID..."
  wait "$DL_PID"
fi

echo "[CMP_BOOT $(date)] starting gen_visual_compare.py..."
/tmp/vchrono/sg/bin/python -u "$SCRIPTS/gen_visual_compare.py" > "$LOG/gen_visual_compare.log" 2>&1
echo "[CMP_BOOT $(date)] ALL_DONE"
