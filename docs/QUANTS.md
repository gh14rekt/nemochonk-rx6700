# Quantization boundaries

Keep a format when an actual retained tensor or engine consumes it. Neither a model filename nor the string `cuda` / `NVFP4` establishes whether code is used on gfx906.

The [reset tensor inventory](MODELS.md) proves mixed Qwen4 trunk consumers, **IQ4_NL PLE** and **Q4_0 DFlash2**. The separate Inkling engine and preparation/CPU code have their own consumers. This cleanup does not delete formats by label.

External GGUF numeric type IDs and block layouts must be interpreted correctly for those inputs. Native internal banks may use a new representation and numerical target; old cache/SAVE IDs, intermediate MMQ bits and reduction order are not compatibility obligations.

The retained Phase, Coeff16 and Front32 pack tests cover finite conversion, storage extents and independent oracles. Selective GDN QKV W4A8 covers its exact matrix scope. CPU pack proof does not establish hardware quality or a complete-model speedup. See [the current goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) for qualification status.
