#!/bin/bash
# Run from the build source root on amude. Zero cycles: host-only pack and capture validation.
set -eu
F=~/strata-rd/qwen4-decode-frontier-20261209
G=/mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208/trunk40.gguf
cycles=$1
shift
for L in "$@"; do
    files=("$F"/ep-window-capture-v1/t2/capture/*-l"$L"-w*.bin
           "$F"/ep-window-dflash-bridge-64fd1568/capture-t3/capture/*-l"$L"-w*.bin
           "$F"/ep-window-capture-v1/t8/capture/*-l"$L"-w*.bin
           "$F"/ep-window-capture-v1/t1/capture/*-l"$L"-w*.bin)
    (IFS=,; "${PROBE:-build/qwen4_head_ep4_cost_probe}" --downexact "$G" "${files[*]}" "$cycles")
done
