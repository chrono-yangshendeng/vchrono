#!/usr/bin/env bash
# Accept either preinstalled Python environments or the original portable archives.
set -euo pipefail
ROOT="${VCHRONO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
ROUND="${1:-setup_envs}"
mkdir -p /tmp/vchrono /data/vchrono_magi2/{repos,bin}
for name in sg vllm_omni; do
  archive=sg-py312.tar
  if [[ "$name" = vllm_omni ]]; then archive=om-py312.tar; fi
  if [[ ! -x "/tmp/vchrono/$name/bin/python" ]]; then
    tar -C /tmp/vchrono -xf "$ROOT/envs/$archive"
  fi
  test -x "/tmp/vchrono/$name/bin/python"
done
checkout_source() {
  local name="$1" repo="$2" dir="/data/vchrono_magi2/repos/$1" rev
  rev=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])' "$ROOT/magi2/revisions.json" "$ROUND" "$name")
  if [[ ! -e "$dir" ]]; then
    git init -q "$dir"
    git -C "$dir" remote add origin "https://github.com/$repo.git"
    git -C "$dir" fetch --depth=1 origin "$rev"
    git -C "$dir" checkout -q --detach FETCH_HEAD
  fi
  if [[ "$(git -C "$dir" rev-parse HEAD)" != "$rev" ]]; then
    echo "Expected $name at $rev for $ROUND. Move aside the existing checkout in $dir." >&2
    exit 1
  fi
  echo "$name: $rev"
}
checkout_source MAGI-2 SandAI-org/MAGI-2
checkout_source sglang sgl-project/sglang
checkout_source vllm-omni vllm-project/vllm-omni
checkout_source Sana NVlabs/Sana
cp -f "${FFPROBE_BIN:-$ROOT/envs/ffprobe}" /data/vchrono_magi2/bin/ffprobe
chmod +x /data/vchrono_magi2/bin/ffprobe
