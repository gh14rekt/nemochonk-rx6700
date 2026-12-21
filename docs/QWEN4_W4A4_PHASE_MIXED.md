# Phase expert arithmetic

`STRATA_Q4_W4A4=g16-g32pp` selects `qwen4-expert-affine-w4a4-g16-decode-g32-prefill-v3`. Decode and speculative verifier rows use per16 activation quantization. Prompt rows use per32; bulk slices use the existing bulk4 path and smaller slices its per32 narrow implementation. A final prompt token handled through target T1 uses decode semantics.

Both phases consume immutable affine W4 GU and midpoint W4 Down banks through native DOT8. Preparation, GU, SwiGLU and Down dispatch must agree on the numerical target and storage extent. Selection is by consumer semantics, not an accidental token-width change.

The ready source `96d59d26` has historical 8/8 cold AgentOps qualification and completed own cache6 state/rollback, filled350K and actual long OpenCode continuation. Full matched warm AgentOps qualification and deployment remain. See [the current goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) for exact identities and evidence; old R12 pending labels are superseded.

Coeff16 and Front32 extend the implementation with their own explicit bank/layout semantics. Their promising component results do not establish full-model quality or additive gains. [Coeff16 notes](../bench/qwen4_decode/QWEN4_COEFF16_RUNTIME.md) and [Front32 notes](../bench/qwen4_decode/QWEN4_FRONT32_RUNTIME.md) describe the retained code.
