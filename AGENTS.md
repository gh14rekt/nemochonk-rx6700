# Rules for agents

This repository holds the NemoChonk engine for six RX 6700 cards. It replaces the instructions of the upstream project.

## Never push to `main`

`main` is copied to a public GitHub repository within minutes, and a published commit cannot be taken back. Push to it only when the operator has approved that specific release in their own words. A finished task, passing tests or an earlier approval are not enough.

## Where work goes

| Work | Branch |
| --- | --- |
| Engine or adapter, unrelated to the graft | `prod` |
| DeepSeek Engram graft | `engram` |
| Measurement scripts | `diag` |
| Service files of one machine | `host-<name>` |
| Unfinished or rejected experiments | `archive/<name>` or your own branch |

- Fix the engine on `prod`, then merge `prod` into `engram`, `diag` and `host-*`. Never merge those back into `prod`.
- Keep `prod` linear, without merge commits. It is what the next release will be made of.
- No force pushes, and no deleting or rewriting of other people's branches. Fetch before you push.
- Run `bash tools/check-branches.sh` before pushing. Details are in [docs/BRANCHES.md](docs/BRANCHES.md).

## What must not be committed

Credentials, keys, addresses, account names, host paths, prompts, answers, model weights, tables or build output. This applies to every branch. Service files on `host-*` may contain the paths of their machine.

## Before you change the running service

Ask the operator before you occupy the cards or stop, restart or replace the service. Check `/metrics` first: other people may be using it. Build and test beside it.

## Checks

- Engine: build with the command in the [README](README.md), then compare tokens, accepted proposals and state digests with the previous build on the cards. Say plainly if a change is not exact.
- Adapter: `python3 -m pytest tests/test_nemo_*.py`.
- Performance: same prompts, settings and power limit for both versions. Report the build, the profile and the spread.
