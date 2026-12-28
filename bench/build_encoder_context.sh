#!/bin/sh
set -eu
if [ "$#" -ne 4 ]; then
  echo 'usage: sh build_encoder_context.sh GUFO_SOURCE IRON_VENV XCLBINUTIL OUTPUT_DIR' >&2
  exit 2
fi
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
gufo=$(CDPATH= cd -- "$1" && pwd -P)
venv=$(CDPATH= cd -- "$2" && pwd -P)
packager=$(realpath "$3")
mkdir -p "$4"
out=$(CDPATH= cd -- "$4" && pwd -P)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export PATH="$venv/bin:$(dirname -- "$packager"):$PATH" PYTHONDONTWRITEBYTECODE=1
site=$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
kit="$site/mlir_aie/include"
peano="$site/llvm-aie"
mkdir -p "$work/bfp" "$work/shared"
cd "$work/bfp"
timeout 100 "$venv/bin/python" "$src/encoder_context_bfp.py" "$gufo" "$work/bfp"
cd "$work/shared"
graph="$work/bfp/bfpgemm.prj"
cp -- "$graph/"*.o .
timeout 15 "$venv/bin/python" "$src/encoder_attention_design.py" --columns 4 > attention.mlir
timeout 30 "$peano/bin/clang++" --target=aie2p-none-unknown-elf -O2 -std=c++20 \
  -D__AIE_API_AIE_ADF_HPP__ -I"$kit" -ffunction-sections -fstack-size-section \
  -c "$src/encoder_attention_kernels.cc" -o encoder_attention_kernels.o
"$venv/bin/python" "$src/merge_encoder_context.py" "$graph/aie.mlir" \
  "$graph/input_with_addresses.mlir" attention.mlir > encoder_joint.mlir
timeout 130 "$venv/bin/aiecc" -j 2 --unified --dynamic-objFifos --peano="$peano" --xclbinutil-path="$packager" \
  --get-xclbin --xclbin-name=bfpgemm.xclbin --get-npu-cpp --npu-cpp-emit-dispatch-shim encoder_joint.mlir
cxx=${CXX:-c++}
"$cxx" -O2 -std=c++20 -shared -fPIC -I"$kit" npu_encoder_joint_sequence.cpp -o bfpgemm_dispatch.so
cat > make_attention.cpp <<'CPP'
#include <fstream>
#include "npu_encoder_joint_encoder_attention.cpp"
int main() {
  const auto txn = generate_txn_encoder_joint_encoder_attention();
  if (!txn || txn->empty()) return 1;
  std::ofstream file("encoder_attention_v2.insts", std::ios::binary);
  file.write(reinterpret_cast<const char*>(txn->data()), txn->size() * sizeof(std::uint32_t));
  return !file;
}
CPP
"$cxx" -O0 -std=c++20 -I"$kit" make_attention.cpp -o make_attention
./make_attention
mv -- bfpgemm.xclbin bfpgemm_dispatch.so encoder_attention_v2.insts "$out/"
