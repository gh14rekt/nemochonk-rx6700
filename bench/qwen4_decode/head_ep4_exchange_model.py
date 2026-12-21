#!/usr/bin/env python3
"""Exhaustive dependency model for the EP4 two-slot exchange, no GPU claims."""
from collections import deque
import json


def search(slots: int, barrier_mask: int, phases: int = 4) -> dict:
    # Rank order is publish -> acquire -> consume. Explore arbitrary skew
    # across two windows. An overwrite is safe only after ALL old readers.
    start = (0, 0, 0, 0)
    seen = {start}
    queue = deque([start])
    transitions = 0
    while queue:
        state = queue.popleft()
        for rank in range(4):
            phase, action = divmod(state[rank], 3)
            if phase == phases:
                continue
            if action == 1 and any(state[p] < phase * 3 + 1 for p in range(4)
                                   if barrier_mask & (1 << p)):
                continue
            if action == 0 and phase >= slots:
                old_done = (phase - slots) * 3 + 3
                if any(value < old_done for value in state):
                    return {"safe": False, "states": len(seen), "transitions": transitions,
                            "counterexample": {"progress": state, "writer": rank,
                                               "phase": phase, "required_consumed": old_done}}
            nxt = list(state)
            nxt[rank] += 1
            nxt = tuple(nxt)
            transitions += 1
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    assert (phases * 3,) * 4 in seen
    return {"safe": True, "states": len(seen), "transitions": transitions}


def main() -> None:
    full = search(2, 15)
    one = search(1, 15)
    partial = search(2, 6)
    assert full["safe"] and not one["safe"] and not partial["safe"]
    print(json.dumps({"status": "PASS_CPU_DEPENDENCY_MODEL", "full_barrier_two_slots": full,
                      "one_slot_detected_unsafe": one, "producer_only_mask_detected_unsafe": partial,
                      "phase_count": 4, "windows": 2,
                      "gpu_execution": False, "memory_visibility_proved": False}, sort_keys=True))


if __name__ == "__main__":
    main()
