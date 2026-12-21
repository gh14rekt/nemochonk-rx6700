# Implement bounded FIFO request admission

Implement `app.py:solve(request)` for a deterministic service admission simulator.
Only `app.py` may change. Input has positive integer `capacity`, positive integer
`max_running`, and an `events` list. Events contain `op` and nonempty string `id`;
submit events also contain positive integer `tokens` no greater than capacity.
Invalid configuration/events raise `ValueError`; booleans do not count as integers.

`submit` appends to a FIFO waiting queue. An ID already running or waiting returns
`{"error":"duplicate"}` and does not change state. `finish` removes a running
request; otherwise return `{"error":"not_running"}`. `cancel` removes either a
running or waiting request; an absent ID returns `{"error":"unknown"}`. IDs may
be reused after completion/cancellation.

After every valid event, admit waiting requests from the head while there is a
free running slot and sufficient unused token capacity. Never skip an oversized
head to admit a later small request. Running requests retain admission order.
Each event result contains `admitted` (IDs admitted after that event) and either
`status` (`submitted`, `finished`, `cancelled`) or the described `error`.

Return `{"events":[...],"running":[...],"waiting":[...],"used":N}`.
`used` counts only running reservations. Empty events are valid. Read the visible
examples, implement the scheduler, then use the independent `check` tool.
