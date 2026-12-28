#!/bin/sh
# Build only the probe's two images and the matched warm-switch transactions.
set -eu
if [ "$#" -ne 5 ]; then
  echo 'usage: sh build_encoder_warm.sh GUFO_SOURCE FLM_SOURCE IRON_VENV XCLBINUTIL OUTPUT_DIR' >&2
  exit 2
fi
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
gufo=$(CDPATH= cd -- "$1" && pwd -P)
flm=$(CDPATH= cd -- "$2" && pwd -P)/flm-dev-kit
venv=$(CDPATH= cd -- "$3" && pwd -P)
packager=$(realpath "$4")
mkdir -p "$5"
out=$(CDPATH= cd -- "$5" && pwd -P)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export PATH="$venv/bin:$(dirname -- "$packager"):$PATH" PYTHONDONTWRITEBYTECODE=1
site=$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export PEANO_INSTALL_DIR="$site/llvm-aie"
kit="$site/mlir_aie/include"
launch="$flm/aie2p-launchlib"
cxx=${CXX:-c++}
mkdir -p "$work/staging" "$work/mm" "$work/attn"
cd "$work/staging"
timeout 100 "$venv/bin/python" "$gufo/src/platform/npu/kernels/bfpgemm/bfpgemm.py" . bfpgemm
cp -- bfpgemm.prj/aie.mlir "$work/mm/design.mlir"
cp -- bfpgemm.prj/*.o "$work/mm/"

compile() {
  timeout 130 "$venv/bin/aiecc" -j 2 --unified --peano="$PEANO_INSTALL_DIR" --xclbinutil-path="$packager" \
    --get-input-with-addresses --get-txn --txn-name=configure.mlir --get-xclbin "$@" design.mlir
}
cd "$work/mm"
compile --dynamic-objFifos --get-npu-cpp --npu-cpp-emit-dispatch-shim --xclbin-name=bfpgemm.xclbin
"$cxx" -O2 -std=c++20 -fPIC -shared -I"$kit" npu_main_sequence.cpp -o bfpgemm_dispatch.so
cd "$work/attn"
timeout 15 "$venv/bin/python" "$src/encoder_attention_design.py" > design.mlir
timeout 30 "$PEANO_INSTALL_DIR/bin/clang++" --target=aie2p-none-unknown-elf -O2 -std=c++20 \
  -D__AIE_API_AIE_ADF_HPP__ -I"$kit" -ffunction-sections -fstack-size-section \
  -c "$src/encoder_attention_kernels.cc" -o encoder_attention_kernels.o
compile --get-npu-insts --xclbin-name=encoder_attention_v2.xclbin
"$venv/bin/python" "$src/package_encoder_warm.py" "$launch/launchlib/tools/make_package.py" \
  "$work/package" "$work/mm" "$work/attn"
"$cxx" -std=c++20 -O2 -I"$launch/launchlib/include" -I"$flm/FLM_DLL/include" \
  "$launch/whisper_encoder/host/make_switch.cpp" -o "$work/make_switch"
"$work/make_switch" --package "$work/package" --out "$work/switch"
mkdir -p "$out/mm" "$out/attn" "$out/switch"
cp -- "$work/mm/bfpgemm.xclbin" "$work/mm/bfpgemm_dispatch.so" "$out/mm/"
cp -- encoder_attention_v2.xclbin "$out/attn/"
cp -- insts_whisper_encoder_attention_encoder_attention.bin "$out/attn/encoder_attention_v2.insts"
cp -- "$work/switch/to_attn.txn" "$work/switch/to_mm.txn" "$out/switch/"
(cd "$out"; sha256sum mm/bfpgemm.xclbin mm/bfpgemm_dispatch.so attn/encoder_attention_v2.xclbin \
  attn/encoder_attention_v2.insts switch/to_attn.txn switch/to_mm.txn > warm.sha256)
