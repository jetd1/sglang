#!/usr/bin/env bash
# Run the pinned source overlay using the installed dependencies of the base image.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=$(cd -- "$here/../.." && pwd -P)

fail() { printf 'Inkling overlay: %s\n' "$*" >&2; exit 1; }
usage() { printf 'Usage: %s --check | MODEL_DIR\n' "$0"; }
[[ $# == 1 ]] || { usage >&2; exit 2; }
if [[ $1 == --help ]]; then
    usage
    exit 0
fi

base=888fd08012199b28e89bdee100497439c473fbf9
base_tree=5066ea9cf2ce646749aa63c507bac8de3f7a1b2f
image_source=${SGLANG_IMAGE_SOURCE:-/sgl-workspace/sglang}
[[ ${SGLANG_BUILD_COMMIT:-} == "$base" ]] || fail "expected image build $base"
[[ $(git -C "$image_source" rev-parse HEAD HEAD^{tree}) == "$base"$'\n'"$base_tree" ]] ||
    fail "unexpected SGLang source checkout in the base image"
[[ -f "$root/python/sglang/__init__.py" ]] || fail 'missing overlay package'
if [[ $1 != --check ]]; then
    [[ -d $1 && -r $1/config.json ]] || fail 'MODEL_DIR must be a local checkpoint'
    model=$(cd -- "$1" && pwd -P)
fi
# Replace, rather than append to, PYTHONPATH so an earlier overlay cannot win.
export PYTHONPATH="$root/python" PYTHONUNBUFFERED=1
unset SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
cd -- "$root"
python3 - "$root/python/sglang/__init__.py" <<'PY'
import importlib.util
from pathlib import Path
import sys

spec = importlib.util.find_spec("sglang")
if spec is None or not spec.origin or Path(spec.origin).resolve() != Path(sys.argv[1]):
    sys.exit("Inkling overlay: Python resolved sglang outside the pinned source")
print(f"Inkling overlay source: {spec.origin}", file=sys.stderr)
PY
[[ $1 != --check ]] || exit 0

exec python3 -m sglang.cli.main serve \
    --model-path "$model" --served-model-name inkling-2-small-sm120 \
    --tensor-parallel-size 8 --expert-parallel-size 8 \
    --moe-a2a-backend none --disable-custom-all-reduce \
    --attention-backend fa4 --bf16-gemm-backend torch --page-size 128 \
    --kv-cache-dtype bf16 --dtype bfloat16 --grammar-backend xgrammar \
    --enable-multimodal --reasoning-parser inkling --tool-call-parser inkling2 \
    --context-length "${INKLING_CONTEXT_LENGTH:-393216}" \
    --max-total-tokens "${INKLING_MAX_TOTAL_TOKENS:-393216}" \
    --max-running-requests "${INKLING_MAX_RUNNING_REQUESTS:-2}" \
    --chunked-prefill-size "${INKLING_CHUNKED_PREFILL_SIZE:-1024}" \
    --mem-fraction-static "${INKLING_MEM_FRACTION_STATIC:-0.75}" \
    --speculative-algorithm DSPARK --host 127.0.0.1 --port "${INKLING_PORT:-30000}"
