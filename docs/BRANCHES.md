# Branches

| Branch | Content |
| --- | --- |
| `main` | Public releases, without the graft. A linear copy of `prod` |
| `prod` | The engine in use, without the graft |
| `engram` | `prod` plus the DeepSeek Engram graft |
| `diag` | `prod` plus measurement scripts |
| `host-*` | Files of one machine, only under `host/<name>/` |

Fix the engine on `prod`, then merge `prod` into the other branches. Changes to the graft stay on `engram`. Nothing is merged back into `prod` from there without a decision to release it. With the graft switched off, `engram` must return the same tokens as `prod`.

Keep `prod` linear and free of private data: no host paths, addresses, credentials, prompts or answers. `bash tools/check-branches.sh` checks which files each branch changes.
