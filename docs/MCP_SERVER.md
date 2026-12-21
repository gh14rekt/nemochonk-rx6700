# Local model operations through MCP

`tools/strata_mcp.py` exposes operations for **prepared Qwen4Exp and Inkling-2-Mini configurations on gfx906**. It uses standard-library Python and JSON-RPC over stdio. This operations server is separate from `serve/mcp.py`, the inference server's retained MCP client for model tool calls.

Configure an MCP client with an absolute checkout path:

```json
{
  "mcpServers": {
    "gcnstrata": {
      "command": "python3",
      "args": ["/path/to/GCNStrata/tools/strata_mcp.py"]
    }
  }
}
```

`--root /path/to/GCNStrata` selects the installation whose `strata-*.json` configs and owned process state are managed. Diagnostics go to stderr; stdout contains protocol messages. Python 3.10 or newer is required. The server uses the installation's `.venv` interpreter when present, otherwise the interpreter that started MCP.

## Available operations

- `strata_status`: running or loading servers, admitted configs and optional AMD/CPU hardware readings. `hardware: false` skips local hardware inspection. No automatic placement or quantization recommendation is made.
- `strata_models`: prepared configurations for `qwen4exp` and `inkling2`, including their admission or missing-artifact problems. Header architecture and typed sidecars determine availability.
- `strata_start`: start an admitted config by its local model ID, optionally overriding the port or a HIP device index for that start. Existing argv/env and session controls remain in the config. `wait_seconds` controls how long the call waits before returning loading status.
- `strata_stop`: ask the API to unload and then stop a process owned by this operations server. A server started elsewhere is only asked to unload. Active requests require explicit `force: true`.
- `strata_logs`: bounded lines from the owned server log or a configured engine log within the installation's allowed paths. `source` is `server` or `engine`; arbitrary paths are not accepted.
- `strata_benchmark`: an explicit short greedy request to an idle running server. It reports observed end-to-end request rates; it does not establish parity, matched A/B performance or a deployment baseline.
- `strata_connect_info`: local API endpoint and client examples, with API key placeholders. Configured credentials are not returned.

The former `strata_install` operation and its platform/model menus are removed. Prepare or migrate artifacts explicitly before exposing the configuration to an agent:

```sh
python setup.py migrate /profiles/qualified.json --output strata-qualified-copy.json
python setup.py validate strata-qualified-copy.json
```

For a new profile, use `setup.py prepare`; [MODELS.md](MODELS.md) documents target and sidecar roles, tokenizer extraction, mixed quantization and exact-profile migration.

## Process ownership

The MCP server records process IDs together with start identities in `.strata-mcp/`. A stale record cannot authorize killing a reused PID. Start and stop operations are serialized; failures and engine logs remain available for diagnosis. An already running external server is reported instead of replaced. No operation changes production selection, clones toolchains or downloads weights.

Client-side authorization remains the client's responsibility. Giving an agent this server exposes real start/stop and inference operations, so point `--root` at the intended experimental installation and use the deployment's existing lease/guard policy for GPU work.
