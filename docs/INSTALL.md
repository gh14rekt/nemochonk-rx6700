# Build and prepare on gfx906

The maintained Qwen4 target is Linux with a gfx906-capable ROCm/HIP stack. Use Python 3.10+, Git, a C++20 compiler, CMake 3.24+, a build tool, and matching rocBLAS/hipBLAS. The existing lab and weights are already provisioned; cleanup does not reinstall them.

## Source build

```sh
cmake -S . -B build-gfx906 \
  -DSTRATA_HIP_GFX906=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_GFX906_QWEN4_HC=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-gfx906 --target strata --parallel 2
```

Use [AMD_HIP](AMD_HIP.md) for the real compiler/library paths and pinned GGML source. Build `strata-poly` explicitly when validating a shared dependency or working on [Inkling](INKLING.md). A new source build is not byte-identical to the deployed e12 or ready Phase release.

Optional Python environment:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`setup.sh` forwards to `setup.py`; it does not install drivers or select production.

## Prepare and launch explicitly

Use [MODELS](MODELS.md) for actual model paths, tensor roles and preparation. Validate an explicit config:

```sh
python3 setup.py validate /absolute/path/candidate.json
python3 -m serve.runtime_config /absolute/path/candidate.json --check-model
```

A separately prepared local API can be launched with:

```sh
python3 serve/server.py --engine strata \
  --config /absolute/path/candidate.json --host 127.0.0.1 --port 8080
```

Use configured API authentication for exposure outside loopback. The installed amude deployment uses [stratactl](OPERATIONS.md); the local development command is not another deployment/promotion controller.

Ordinary Qwen4 serving requires cache6/period16384/conversation-cache0. For the production cyclic PP4 profile supply `--vision-exe` and `--mmproj` together to setup and preserve the [resident CPU settings](OPERATIONS.md#current-production). Text-only lab configurations may omit both.

## Validation

Use meaningful [host and runtime checks](TEST_REQUESTS.md). `STRATA_BUILD_TESTS=ON` exposes the retained CMake tests. CPU-only configure/build can test preparation and host code; it does not qualify gfx906 arithmetic.

For `expert_parity` / `pool_test`, generate deterministic fixtures with `tools/make_cpu_expert_fixture.py` in a temporary directory, pass the explicit file, and remove it after the check. Do not assume model-weight fixtures exist in a clean checkout.

The current [handover](HANDOVER.md) records the cleanup build and test evidence. The [goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) separately records completed and pending release gates.
