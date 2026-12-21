#!/bin/sh
# ds4 0454c459cdbdb96d93840a2940fce86502085d61. Build: ./oracle.sh [ds4-dir]
# Run: ./oracle model.gguf new-output-dir 1 42 17 + +   (+ feeds back argmax)
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
cd "${1:-$here/ds4}"
# Pin the exact line locations in mistral5_ref_forward_token; instrument only
# the compiler input, leaving upstream source, graph and arithmetic intact.
printf '%s  ds4.c\n' 6baca374bb9f8f2205b68d140d3ba90d79b7ac85f560fa38c55255ad7c617250 | sha256sum -c -
{
    sed '
74110i static void dump_row(unsigned, const char *, int, const float *, unsigned);
74125a dump_row(pos, "embed", -1, R, wr_dim);
74141a dump_row(pos, "mix", il, R, wr_dim);
74160a dump_row(pos, "b", il, R, wr_dim);
74165a dump_row(pos, "norm", -1, normed, E);
' ds4.c
    cat "$here/oracle.c"
} | gcc -x c - -I. -DDS4_NO_GPU -std=gnu11 -O2 -march=native -ffunction-sections -fdata-sections -Wl,--gc-sections -pthread -lm -o "$here/oracle"
