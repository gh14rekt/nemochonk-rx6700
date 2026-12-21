# Fix misleading inference throughput accounting

The service's per-request counters include reused input, fresh input, generated
tokens, native prefill/decode durations and MTP drafts. The dashboard currently
overstates prefill speed for cached requests and averages unrelated request rates.
Repair `app.py:solve` while retaining its JSON interface. Only `app.py` may change.

Input: `{"rows": [...]}`. Every row has nonnegative integer `prompt_total`,
`reused`, `generated`, `draft_offered`, `draft_accepted`; nonnegative finite
`prompt_ms` and `decode_ms`. Reused cannot exceed prompt_total, and accepted
cannot exceed offered. Reject an invalid row with `ValueError` (booleans are not
numbers here). Valid empty input is supported.

Return integer totals `fresh`, `reused`, `generated`, `draft_offered`,
`draft_accepted`; duration totals `prompt_ms`, `decode_ms`; and `pp_tps`, `tg_tps`,
`acceptance`. PP is total fresh tokens / total measured prefill seconds, including
the measured time of cache-only requests. TG uses total generated / total decode
seconds. Acceptance is total accepted / total offered. Return null for a rate
with a zero denominator. Round duration totals and rates to six decimal places.

Use `python3 -B test_public.py` for visible examples and the `check` tool for the
independent regression oracle. Do not infer success from printed test output.
