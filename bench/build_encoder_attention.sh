#!/bin/sh
set -eu
if [ "$#" -ne 3 ]; then
  echo 'usage: sh build_encoder_attention.sh IRON_VENV XCLBINUTIL OUTPUT_DIR' >&2
  exit 2
fi
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
venv=$(CDPATH= cd -- "$1" && pwd -P)
packager=$(realpath "$2")
mkdir -p "$3"
out=$(CDPATH= cd -- "$3" && pwd -P)
export PATH="$venv/bin:$PATH"
site=$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
peano="$site/llvm-aie"
cd "$out"
timeout 15 "$venv/bin/python" "$src/encoder_attention_design.py" > encoder_attention.mlir
timeout 30 "$peano/bin/clang++" --target=aie2p-none-unknown-elf -O2 -std=c++20 \
  -D__AIE_API_AIE_ADF_HPP__ -I"$site/mlir_aie/include" -ffunction-sections -fstack-size-section \
  -c "$src/encoder_attention_kernels.cc" -o encoder_attention_kernels.o
timeout 180 "$venv/bin/aiecc" -j 2 --unified --peano="$peano" --device-cache="$out/cache" \
  --xclbinutil-path="$packager" --get-xclbin --xclbin-name=encoder_attention_v2.xclbin \
  --get-npu-insts encoder_attention.mlir
set -- insts_*_encoder_attention.bin
if [ "$#" -ne 1 ] || [ ! -s "$1" ]; then
  echo 'expected one encoder attention instruction stream' >&2
  exit 1
fi
mv -- "$1" encoder_attention_v2.insts
