# Debug retry-budget and timeout interactions

The retry simulator has several independent defects. A reported failure is:
`max_attempts=2`, two retryable errors, then success incorrectly returns success
after a third attempt. Repair `app.py:solve`; only that file may change.

Input contains `responses`, positive integers `max_attempts`, `timeout_ms`, and
nonnegative integers `base_delay_ms`, `max_delay_ms`. Each response has boolean
`ok`, boolean `retryable`, and nonnegative integer `latency_ms` and
`retry_after_ms`. Booleans are not integers; invalid data raises `ValueError`.
There are at least `max_attempts` responses. No real sleeping occurs.

Start with elapsed=0, attempts=0. Each started attempt increments attempts.
If its latency would reach or exceed the deadline, return `timeout` at exactly
timeout_ms, even if that response says ok. Otherwise add latency. An ok response
returns `success`; a nonretryable response or the last allowed failed attempt
returns `failed`. Between attempts, wait
`max(min(base_delay_ms * 2**(attempts-1), max_delay_ms), retry_after_ms)`.
Retry-After may exceed the backoff cap. If a wait reaches/exceeds the deadline,
record only the actual remaining wait, then return timeout at the deadline.

Return `status`, `attempts`, `elapsed_ms`, `delays_ms` (actual waits in order).
Use the public test, inspect failures, and use `check` to exercise independent
boundary cases. The agent chooses its own debugging sequence.
