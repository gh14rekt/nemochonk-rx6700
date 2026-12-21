"""Explicit native serving/cold-benchmark cache semantics; no model or GPU work."""
from __future__ import annotations

import re


def integer_option(argv, name, default):
    """Resolve one integer option, rejecting ambiguous or atoi-to-zero spellings."""
    values = []
    for i, value in enumerate(argv):
        if value == name:
            if i + 1 == len(argv):
                raise ValueError(f"{name} requires an integer")
            values.append(argv[i + 1])
        elif value.startswith(name + "=") or value.startswith(name + " "):
            values.append(value[len(name) + 1:].strip())
    if len(values) > 1:
        raise ValueError(f"duplicate {name}: retain one explicit value")
    if not values:
        return default
    if not re.fullmatch(r"[+-]?[0-9]+", values[0]):
        raise ValueError(f"{name} requires an integer; native atoi must not silently disable caching")
    return int(values[0])


def native_cache_policy(cfg, argv=None):
    """Production is the default. Cold runs require an explicit separate profile.

    This validates native Qwen only. Callers must select that engine first.
    Omitted --prompt-cache retains its documented native default of six.
    Checkpoint count is independent of the optional host conversation parking
    budget; this function never adds a memory budget or rewrites arguments.
    """
    profile = cfg.get("cache_profile", "production")
    if profile not in ("production", "cold-benchmark"):
        raise ValueError("cache_profile must be production or cold-benchmark")
    args = cfg.get("args", []) if argv is None else argv
    count = integer_option(args, "--prompt-cache", 6)
    if count < 0:
        raise ValueError("--prompt-cache must be non-negative")
    if profile == "production" and count == 0:
        raise ValueError("production requires --prompt-cache > 0 (native default 6); "
                         "use a separate cache_profile=cold-benchmark config for deliberately cold measurements")
    if profile == "cold-benchmark" and count != 0:
        raise ValueError("cache_profile=cold-benchmark requires explicit --prompt-cache 0")
    return {"profile": profile, "checkpoints": count,
            "checkpoint_every": integer_option(args, "--prompt-cache-every", 16384),
            "conversation_cache_mib": integer_option(args, "--conversation-cache-mib", 0)}
