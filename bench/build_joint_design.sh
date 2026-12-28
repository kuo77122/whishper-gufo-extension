#!/bin/sh
set -eu
if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
  echo 'usage: sh build_joint_design.sh IRON_VENV XCLBINUTIL OUTPUT_DIR [joint|decoder_attention|decoder_attention_vector|decoder_attention_vector5|decoder_attention_vector8|decoder_attention_bf16x2|decoder_attention_partition4|decoder_attention_header]' >&2
  exit 2
fi
variant=${4:-joint}
case $variant in
  joint) design=joint; sequences='gemm attention' ;;
  decoder_attention|decoder_attention_vector|decoder_attention_vector5|decoder_attention_vector8|decoder_attention_bf16x2|decoder_attention_partition4|decoder_attention_header)
    design=decoder_attention
    sequences='self_attention cross_attention'
    chunks=2
    while [ "$chunks" -le 28 ]; do
      sequences="$sequences self_attention_$chunks"
      chunks=$((chunks + 1))
    done
    ;;
  *) echo 'unknown design' >&2; exit 2 ;;
esac
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
venv=$(CDPATH= cd -- "$1" && pwd -P)
packager=$(realpath "$2")
mkdir -p "$3"
out=$(CDPATH= cd -- "$3" && pwd -P)
export PATH="$venv/bin:$PATH"
ulimit -v 6291456
site=$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
peano="$site/llvm-aie"
cd "$out"
case "$variant" in
  decoder_attention_vector[58]) set -- --workers "${variant##*vector}" ;;
  decoder_attention_bf16x2) set -- --workers 8 ;;
  decoder_attention_partition4) set -- --partition-width 4 ;;
  decoder_attention_header) set -- --partition-width 4 --workers 8 ;;
  *) set -- ;;
esac
timeout 15 "$venv/bin/python" "$src/${design}_design.py" "$@" > "$design.mlir"
case "$variant" in
  decoder_attention_vector*|decoder_attention_partition4|decoder_attention_header) set -- -std=c++20 -D__AIE_API_AIE_ADF_HPP__ -DWHISPER_AIE_VECTOR -I"$site/mlir_aie/include" ;;
  decoder_attention_bf16x2) set -- -std=c++20 -D__AIE_API_AIE_ADF_HPP__ -DWHISPER_AIE_VECTOR -DWHISPER_AIE_BF16X2 -I"$site/mlir_aie/include" ;;
  *) set -- ;;
esac
# Prefer compact loops; unrolling the scalar attention overflows tile program RAM.
timeout 30 "$peano/bin/clang++" --target=aie2p-none-unknown-elf -Os \
  -fno-unroll-loops -ffunction-sections "$@" -c \
  "$src/${design}_kernels.cc" -o "${design}_kernels.o"
timeout 90 "$venv/bin/aiecc" -j 2 --unified --peano="$peano" \
  --device-cache="$out/cache" --xclbinutil-path="$packager" \
  --get-xclbin --xclbin-name="$design.xclbin" --get-npu-insts "$design.mlir"
for sequence in $sequences; do
  set -- insts_*_"$sequence".bin
  if [ "$#" -ne 1 ] || [ ! -s "$1" ]; then
    echo "expected one instruction stream for $sequence" >&2
    exit 1
  fi
  mv -- "$1" "$sequence.insts"
done
case "$variant" in
  decoder_attention_bf16x2|decoder_attention_header) mv -- "$design.xclbin" "$variant.xclbin" ;;
esac
