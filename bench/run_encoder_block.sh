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
export GUFO_BENCH_BINARY
launcher=$(sed 's|"\$here/libexec/gufo"|"$GUFO_BENCH_BINARY"|' "$root/bin/gufo")
case "$launcher" in
  *'"$GUFO_BENCH_BINARY" "$@"'*) ;;
  *) echo 'unexpected Gufo portable launcher; use the matching v0.45.0 archive' >&2; exit 2 ;;
esac
exec sh -c "$launcher" "$root/bin/gufo" "$@"
