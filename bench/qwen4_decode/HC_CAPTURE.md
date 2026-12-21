# Actual Qwen4 HC frames

`STRATA_Q4_HC_CAPTURE_DIR` enables bounded diagnostic copies before and after
the ordinary verifier HC read. Ordinary dispatch is unchanged. Run this arm
separately from clean TG: D2D copies are part of the captured verifier graph,
and the host exports after its normal completion.

For a direct verifier diagnostic under an existing caller-owned lease, use an
existing empty directory and:

```
STRATA_Q4_HC_CAPTURE_DIR=/absolute/empty/capture
STRATA_Q4_HC_CAPTURE_LAYERS=0,3,20,39
STRATA_Q4_HC_CAPTURE_T=8
STRATA_Q4_HC_CAPTURE_WINDOWS=2
STRATA_Q4_HC_CAPTURE_SKIP=4
```

The default limit is two windows per width, at most eight selected layers and
sixteen windows per width. Prompt-tail calls are excluded. Each verifier has
its own staging allocation and instance ID. The hook rejects grouped, split
or nonnative BF16 HC inputs. It records original R, pending block output and
injection (zero when unused), updated R, low-rank activation, inverse RMS,
injection output, mixed activation, FP32 norm weights and the window token
IDs. The raw BF16 down/up/inject weights remain in the pinned native pack.

The format is `Q4HCCAP1`, eighteen little-endian int64 fields, contiguous FP32
arrays and int32 token IDs. `hc_capture.py` is the strict format reader.

```
python3 bench/qwen4_decode/hc_capture.py /absolute/capture --out /absolute/pair
```

Pair selection requires both halves of every requested layer, matching width,
apply/inject/epsilon parameters and norm weights, plus changed actual inputs
and mixed outputs in the first row. This makes A-to-B-to-A graph replay test
stale buffers at every tested prefix width. T1 through T7 prefixes of actual
T8 frames are explicitly labelled as prefixes; they are not actual trajectories
captured at those narrower verifier widths.

CPU writer/reader, extent, bounds and variable-width/instance tests:

```
cd bench/qwen4_decode
python3 -m unittest test_hc_capture test_capture
```
