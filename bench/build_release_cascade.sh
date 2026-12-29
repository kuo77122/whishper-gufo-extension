#!/bin/sh
# Build the original full-window NPU+CPU release design, without FastFlowLM assets.
set -eu
if [ "$#" -ne 2 ]; then
  echo 'usage: sh bench/build_release_cascade.sh MLIR_AIR_SOURCE OUTPUT_DIR' >&2
  exit 2
fi
scripts=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
air=$(CDPATH= cd -- "$1" && pwd -P)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
kernel="$air/programming_examples/flash_attention/kernel_fusion_based/attn_npu2.cc"
python3 "$scripts/cascade_exp2_ablation.py" "$kernel" "$work/rebase.cc" rebase
python3 "$scripts/build_encoder_cascade.py" "$air" "$2" \
  --valid-keys 1500 --kernel-source "$work/rebase.cc"
