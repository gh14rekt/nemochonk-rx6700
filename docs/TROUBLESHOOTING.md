# Troubleshooting Qwen4

Start with actual source, executable, selected configuration and process arguments. API health, model-loaded state and correct inference are separate observations. [OPERATIONS](OPERATIONS.md) records the current lifecycle route.

## Configuration refused

Run `python3 setup.py validate /absolute/path/config.json` and inspect actual GGUF headers. Check paths inside the process's mount namespace. New native Qwen is text-first; remove retired vision/modality/numerical controls rather than hiding admission errors. `setup.py migrate` does not qualify an obsolete profile.

Do not infer weights from an API alias or quant filename. Preserve required target, PLE and drafter inputs; [MODELS](MODELS.md) lists the observed inventory.

## Build or HIP failure

Use the real gfx906 compiler/libraries and pinned GGML source from [AMD_HIP](AMD_HIP.md). CUDA-shaped sources are part of the HIP graph. After changing toolchain or dependency identity, use a fresh build directory. Preserve the failing command and concise diagnostic.

A successful link without devices does not rule out a missing code object or runtime arithmetic problem. Native and Inkling shared dependencies must remain buildable.

## Cache, state or memory failure

Verify actual cache6/period16384/conversation-cache0 arguments, then compare HTTP cached tokens with native read/reuse work. An edited tail may correctly restore an earlier periodic checkpoint. An arbitrary token LCP is not a recurrent-state restore point.

Record physical owners, expert residency, tensor extents and actual dispatch. Check STOP/drain and exceptional unwind before releasing buffers. New numerical/session identities may intentionally differ from historical SAVE; reject incompatible state instead of preserving old labels by policy.

Use the [decision ledger](goals/ledger.md) to avoid repeating closed profiles. A component improvement does not discharge task quality or full-model state checks.

## Missing historical path

Use [EVIDENCE](EVIDENCE.md) and the existing `tools/restore_evidence.py` to restore exact blobs into an isolated directory. Old manifests retain their original meaning. Restoring an old script does not make it the current deployment route.
