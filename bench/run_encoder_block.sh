#!/bin/sh
# Use the pinned portable release's XRT/library environment without installing it.
set -eu
if [ "$#" -lt 3 ]; then
  echo 'usage: sh run_encoder_block.sh GUFO_PORTABLE_DIR BENCH_BINARY FIXTURE_DIR [ITERATIONS [POOL_SHARES]]' >&2
  exit 2
fi
root=$(CDPATH= cd -- "$1" && pwd -P)
GUFO_BENCH_BINARY=$(realpath "$2")
if [ ! -x "$GUFO_BENCH_BINARY" ]; then
  echo "not an executable: $GUFO_BENCH_BINARY" >&2
  exit 2
fi
shift 2
GUFO_BENCH_NPU_DESIGNS=${GUFO_NPU_DESIGNS-}
export GUFO_BENCH_BINARY GUFO_BENCH_NPU_DESIGNS
launcher=$(sed \
  -e 's|"\$here/libexec/gufo"|"$GUFO_BENCH_BINARY"|' \
  -e 's|^export GUFO_NPU_DESIGNS="\$root/bin/share/gufo/npu"$|export GUFO_NPU_DESIGNS="${GUFO_BENCH_NPU_DESIGNS:-$root/bin/share/gufo/npu}"|' \
  "$root/bin/gufo")
case "$launcher" in
  *'"$GUFO_BENCH_BINARY" "$@"'*) ;;
  *) echo 'unexpected Gufo portable launcher; use the matching v0.45.0 archive' >&2; exit 2 ;;
esac
exec sh -c "$launcher" "$root/bin/gufo" "$@"
