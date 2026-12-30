#!/usr/bin/env bash
# Single NVL4 node; run in a fresh allocation after reservation and idle checks.
set -euo pipefail
cd "${EVAL_ROOT:-$(dirname "$0")}"
work=/data/vchrono_magi2
root="${VCHRONO_ROOT:?Set VCHRONO_ROOT to the shared benchmark root}"
src="$root"
if [[ -d source/magi2 ]]; then
  src="$PWD/source"
  if [[ ! -e "$src/envs" ]]; then ln -s "$root/envs" "$src/envs"; fi
fi
mkdir -p logs "$work"/{tmp,bin,ckpt,repos} /tmp/vchrono
export HF_HOME="$work/tmp/hf" HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DOWNLOAD_TIMEOUT=300 HF_HUB_ETAG_TIMEOUT=60
export HF_HUB_DISABLE_PROGRESS_BARS=1
export UV_CACHE_DIR="$work/tmp/uv" UV_LINK_MODE=copy
export VCHRONO_ROOT="$src"
echo "bootstrap $(date -u)"
if [[ ! -s "$work/ckpt/manifest.json" ]]; then
  "${HF_PYTHON:-/opt/conda/envs/torch-base/bin/python}" -u "$src/magi2/scripts/download_magi2.py" >logs/download.log 2>&1 &
  download=$!
fi
bash "$src/magi2/scripts/setup_envs.sh" setup_envs_cmp
sg=/tmp/vchrono/sg/bin/python
uv pip install --python "$sg" --no-deps 'flash-attn-4[cu13]==4.0.0b33' xgrammar==0.2.9 dill==0.4.0
if [[ ! -d "$work/sol_attn_lse/sol_attn" ]]; then
  uv pip install --python "$sg" --no-deps --target "$work/sol_attn_lse" "$work/repos/Sana/techniques/sparse_backends"
fi
"$sg" - <<'PY'
import hashlib
from pathlib import Path
p = Path("/data/vchrono_magi2/sol_attn_lse/sol_attn/interface.py")
src = p.read_bytes()
if hashlib.sha256(src).hexdigest() == "2d7cd74f7528f883cb41c23b3ac6a1f6b7a2ae82eafdef10c198f335af66c378":
    src = src.replace(b"    return output\n", b"    return output, lse\n", 1)
    p.write_bytes(src)
assert hashlib.sha256(src).hexdigest() == "d4781c3a4e7c05e8f9248e32eddc2d76f82bef098a19cd37df5457485dca513c"
PY
if [[ ! -e "$work/bin/ffmpeg" ]]; then
  ln -s "$("$sg" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$work/bin/ffmpeg"
fi
echo "engines ready $(date -u)"
if [[ -n "${download:-}" ]]; then wait "$download"; fi
"$sg" - "$src/magi2/results/ckpt_manifest.json" <<'PY'
import json,sys
from pathlib import Path
actual=json.loads(Path("/data/vchrono_magi2/ckpt/manifest.json").read_text())
for k,v in json.loads(Path(sys.argv[1]).read_text()).items():
    if isinstance(v,dict):
        assert actual[k]["revision"]==v["revision"], k
PY
echo "all ready $(date -u)"
