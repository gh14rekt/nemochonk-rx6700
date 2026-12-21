# An external model supervisor

An external supervisor can launch the GCNStrata server with an already prepared, validated configuration. It must own its own process lifecycle and avoid conflicting with an installed deployment's lease or selection mechanism. The two admitted target families remain Qwen4Exp and Inkling-2-Mini.

Use an explicit command equivalent to:

```sh
python3 serve/server.py --engine strata \
  --config /absolute/path/qualified.json --host 127.0.0.1 --port 8080
```

Choose the port expected by the supervisor and allow its measured model-load time. Verify `/health` and the actual loaded model before sending work. Test graceful stop, engine drain and memory release on the current gfx906 build; an old supervisor test on another platform does not qualify the current process or cache behavior.

For a reverse proxy, configure allowed host names and API authentication deliberately; see [REVERSE_PROXY](REVERSE_PROXY.md). Keep credentials out of committed configuration examples and evidence. Do not let a generic supervisor overwrite a release selection managed by the maintained four-GPU control plane; [OPERATIONS](OPERATIONS.md) describes that boundary.

## Historical record

The [original profile and measurements](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/LLAMA_SWAP.md) remain pinned in Git history. Their installer menus, other-hardware recipes and numerical results describe that revision, not the current gfx906 deployment.
