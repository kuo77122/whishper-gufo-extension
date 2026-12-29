#!/bin/sh
# Use Gufo's real JSON and CPU host helpers without building the Gufo server.
set -eu
if [ "$#" -ne 1 ]; then
  echo 'usage: sh tests/run_cpu.sh GUFO_V0_45_0_SOURCE_DIR' >&2
  exit 2
fi
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
gufo=$(CDPATH= cd -- "$1" && pwd -P)
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
python3 "$root/tests/tokenizer_fixture.py" "$build"
cargo rustc --locked --manifest-path "$gufo/Cargo.toml" --target-dir "$build/rust" \
  --package gufo-json --lib --crate-type staticlib
"${CXX:-c++}" -std=c++23 -O2 -pthread -I"$root/src" -I"$gufo" -I"$gufo/include" \
  -I"$gufo/src/formats/json/include" "$root/tests/regression.cpp" \
  "$root/src/whisper_audio.cpp" "$root/src/whisper_text.cpp" "$root/src/whisper_decode_policy.cpp" \
  "$gufo/src/formats/json/cpp/json.cpp" "$gufo/src/platform/npu/host_ops.cpp" \
  "$build/rust/debug/libgufo_json.a" -ldl -lm -o "$build/regression"
"$build/regression" "$build"
