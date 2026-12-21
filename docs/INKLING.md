# Inkling: separate strata-poly engine

`strata-poly` is the existing Inkling-2-Mini engine under `src/poly/`. Its target architectures are `inkling2` and compatible `inkling2_loop`; it retains its model-specific native DFlash2, resident experts, TP2/DualTP, distributed output projection and state handling.

This engine is separate from the active Qwen4 text-first frontier. Qwen4 changes do not inherit Inkling's historical qualification matrix, and cleanup is not an Inkling rewrite. Preserve shared dependencies that Inkling actually consumes and compile/link it when those dependencies change.

```sh
cmake --build build-gfx906 --target strata-poly --parallel 2
```

Use [model preparation](MODELS.md) and explicit Inkling configurations. A stored qualified executable is not equivalent to current source.

The historical V8 R3 source is `bd13ef75708dfa70cf27561d37ce682583db0870`, ELF SHA-256 `63c079c4b92afa476aadd09cc066abfefcd36e31e2028d57cf2804a26135c8da`. It is not the selected Qwen4 service. Its [qualification summary](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/results/2026-11-27-gfx906-inkling2-v8/README.md), [historical goals](https://github.com/0FL01/GCNStrata/tree/dbecb5fc255a3366f764f116ef84050ea7556628/docs/goals) and required raw evidence remain recoverable through [EVIDENCE](EVIDENCE.md).
