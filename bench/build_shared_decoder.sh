#!/bin/sh
# Generate the shared decoder XDNA2 image, projection dispatcher and attention sequences.
set -eu
if [ "$#" -ne 4 ]; then
  echo 'usage: sh build_shared_decoder.sh GUFO_SOURCE IRON_VENV XCLBINUTIL OUTPUT_DIR' >&2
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
export PATH="$venv/bin:$(dirname -- "$packager"):$PATH"
export PYTHONDONTWRITEBYTECODE=1
ulimit -v 6291456
site=$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
kit="$site/mlir_aie/include"
peano="$site/llvm-aie"
q8="$gufo/src/platform/npu/kernels/q8gemm"

# The upstream IRON graph is dimensioned for eight worker columns. Only
# restrict the partition width; it still uses the original Gufo kernel.
mkdir -p "$work/q8_src" "$work/merged"
cp -- "$q8/q8gemm.cc" "$work/q8_src/"
sed -e 's/^COLS, ROWS = 8, 4$/COLS, ROWS = 4, 4/' -e 's/n_cols=None/n_cols=COLS/g' \
  "$q8/q8gemm.py" > "$work/q8_src/q8gemm.py"
grep -qx 'COLS, ROWS = 4, 4' "$work/q8_src/q8gemm.py"
(cd "$work"; timeout 90 "$venv/bin/python" "$work/q8_src/q8gemm.py" "$work/q8_built")
sh "$src/build_joint_design.sh" "$venv" "$packager" "$work/attention" decoder_attention_header

cd "$work/merged"
q8_build="$work/q8_built/q8gemm.prj"
cp -- "$q8_build/q8gemm.o" "$work/attention/decoder_attention_kernels.o" .
"$venv/bin/python" "$src/merge_decoder_design.py" "$q8_build/aie.mlir" \
  "$q8_build/input_with_addresses.mlir" "$work/attention/decoder_attention.mlir" > decoder.mlir
timeout 90 "$venv/bin/aiecc" -j 2 --unified --peano="$peano" --xclbinutil-path="$packager" \
  --get-xclbin --xclbin-name=decoder_shared.xclbin --get-npu-cpp --npu-cpp-emit-dispatch-shim decoder.mlir
cxx=${CXX:-c++}
"$cxx" -O2 -std=c++20 -shared -fPIC -I"$kit" npu_decoder_shared_sequence.cpp -o decoder_shared_dispatch.so

# The compiler emits the dynamic Q8 dispatcher and a separate C++ builder
# for each constant attention sequence. Build the constant builders into
# this one host program to write the instruction files, not runtime code.
for builder in npu_decoder_shared_*attention*.cpp; do
  name=${builder#npu_decoder_shared_}; name=${name%.cpp}
  printf '#define dispatch_abi abi_%s\n#define dispatch_generate gen_%s\n#define dispatch_last_refusal error_%s\n#include "%s"\n#undef dispatch_abi\n#undef dispatch_generate\n#undef dispatch_last_refusal\n' \
    "$name" "$name" "$name" "$builder"
done > make_sequences.cpp
{
  printf '#include <fstream>\nint main() {\n'
  for builder in npu_decoder_shared_*attention*.cpp; do
    name=${builder#npu_decoder_shared_}; name=${name%.cpp}
    printf '{ auto t = generate_txn_decoder_shared_%s(); if (!t) return 1; std::ofstream f("%s.insts", std::ios::binary); f.write(reinterpret_cast<const char*>(t->data()), t->size() * sizeof(uint32_t)); if (!f) return 2; }\n' \
      "$name" "$name"
  done
  printf '}\n'
} >> make_sequences.cpp
"$cxx" -O0 -I"$kit" -std=c++20 make_sequences.cpp -o make_sequences
./make_sequences
set -- ./*.insts
[ "$#" -eq 29 ]
mv -- decoder_shared.xclbin decoder_shared_dispatch.so "$@" "$out/"
