# Repair the speculative stream journal

Only edit `app.py`. Repair `solve(request)` for a gateway replaying **one**
request from a snapshot of an at-least-once delivery queue. A verifier may
accept several draft tokens at once. The client cannot retract text; bill for
committed tokens, not packets, characters or speculative work.

## Wire contract

Input is a JSON object with exactly these fields:

- `prompt`, `cached`: nonnegative integers, `cached <= prompt`.
- `limit`: positive integer maximum completion tokens.
- `stops`: list of nonempty strings (possibly no stops).
- `events`: list of objects. Each has `seq`, `epoch` (nonnegative integers)
  and `op` plus exactly the additional fields below:

| op | extra fields |
|---|---|
| `draft` | `rows`: nonempty list of strings (each string, even `""`, is one token) |
| `verify` | `through`: nonnegative integer; `fix`: string or null (required) |
| `fence` | `keep`: nonnegative integer |
| `end` | `reason`: `eos` or `cancel` |

Raise `ValueError` for any contract violation. Integers exclude booleans and
floats. Validate **all** shapes/types/ranges above, even for ignored events.
Sequence numbers are global, starting at 0. Collapse identical duplicates
(object key order irrelevant); conflicting records for one seq are invalid
anywhere. Replay in sequence order only up to the first missing seq, exclusive.
Return that missing number as `next`, and the sorted distinct received numbers
beyond it as `pending`. Never execute pending events. Terminal streams still
advance `next` across contiguous deliveries.

## Replay

Start in epoch 0 with an immutable accepted prefix and a provisional suffix,
both empty. Positions count completion tokens from zero, excluding the prompt.
**Only** apply these semantic checks/transitions during replay: after terminal
ignore everything; otherwise ignore lower epochs (including old fences), and
reject higher epochs with `ValueError`. In the current epoch:

- `draft` appends provisional rows. They neither stream nor trigger stops.
- `verify` promotes rows until the accepted count equals `through` (absolute,
  inclusive bounds: current accepted count through total rows). Null `fix`
  leaves the rest provisional. Otherwise discard the remaining suffix and
  append `fix` as one accepted target token, even if the suffix was empty.
  Check bounds before processing any tokens in this event.
- `fence` truncates total rows to `keep` (same bounds), then increments epoch
  by one. Retained provisional rows transfer to the new worker. Accepted rows
  and stop matching state survive. Invalid bounds raise `ValueError`.
- `end` terminates with the supplied reason. Flush held accepted text, even on
  cancel. Every termination discards all provisional rows.

Process newly accepted tokens in order. Scan their concatenated text by Unicode
code point, case sensitive. On the first **ending** position completing any
stop, choose the longest match ending there. Suppress that match and everything
following, terminate with `stop`. Count the entire token containing the final
character, but no later tokens (not even a fix from this verify). Otherwise,
when the accepted count reaches `limit`, terminate with `length` and flush held
text. A match anywhere in that last token wins over length.

Emit at most **one** nonempty chunk per replayed event, tagged with its logical
seq. While open, hold back exactly the longest suffix of accepted text that is
a proper prefix of any stop; emit all other not-yet-emitted accepted text.
On termination emit all remaining visible text. Do not flush merely because
the snapshot ends. Never emit provisional text.

## Result

Return exactly this shape (shown for an empty journal with a fully cached
three-token prompt):

```json
{"next":0,"pending":[],"epoch":0,"chunks":[],"held":"","finish":null,
 "usage":{"fresh":0,"cached":3,"offered":0,"accepted":0,"discarded":0,
          "provisional":0,"generated":0,"total":3}}
```

`chunks` is in replay order, entries `{"seq":N,"text":"..."}`. `held` is
unreleased accepted text (empty after termination); `finish` is null while
open. Report final epoch. `fresh = prompt - cached`. Count only applied work:
`offered` counts all draft rows appended, `accepted` counts draft rows actually
committed, `provisional` counts remaining draft rows, `discarded` counts every
other offered row (including verified batch tails skipped at termination).
`generated` counts committed draft **and** target tokens, including hidden and
held ones. `total = prompt + generated`.

See `examples.json`, run `python3 test_public.py`, then use `check`.
