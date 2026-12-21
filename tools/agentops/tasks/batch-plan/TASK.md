# Plan deadline-aware inference batches

Implement `app.py:solve(request)`. Only change `app.py`. Given an offline queue,
choose which jobs to serve and return an exact optimal schedule on one GPU.

Input has `memory` (GPU capacity), `width` (batch size limit), `setup` (adapter
load time), and a list `jobs`. Each job has a unique string `id`, a string
`adapter`, positive integers `memory`, `ticks`, `deadline`, `reward`, and
`needs` (a list of prerequisite job IDs). Global `memory` and `width` must be
positive integers; `setup` must be a nonnegative integer. Raise `ValueError`
for invalid numbers (booleans are not integers), duplicate IDs or unknown
prerequisites. All fields are present and string/list types are guaranteed.

- Start at time 0 with no adapter loaded. Run nonempty batches back to back.
  Each job is optional and may run at most once. All its prerequisites must
  finish in **earlier** batches. Cycles are allowed but cannot be served.
- Batch at most `width` jobs of the same adapter. Their summed memory must fit
  `memory`; the full capacity is available again for the next batch.
- Batch duration is the maximum job `ticks` plus `setup` unless the immediately
  previous batch used this adapter (then add zero). All members finish together
  and each must finish at or before its own absolute `deadline`.

Return `{"reward":R,"finish":T,"batches":[["a","b"],["c"]]}` with the
sum of served rewards, final time, and chronological batches of sorted IDs.
Maximize reward, then minimize finish time, then choose the lexicographically
smallest **nested** list of IDs (Python list/string order). The empty schedule
has reward and finish time zero.

At most 12 jobs per request, width at most 3, deadlines at most 40, all other
valid numbers at most 1000. At most two requests exceed 8 jobs per check.
Use dynamic programming or equivalent pruning, not permutation enumeration.
See `examples.json`, run `python3 test_public.py`, then use `check`.
