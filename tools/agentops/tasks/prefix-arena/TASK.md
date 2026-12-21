# Repair the paged KV prefix arena

Implement `solve(request)` in `app.py` (the only writable file). The starter
models private pages and gets sharing and memory pressure wrong. Each call
starts empty. The request object has positive integers `pages` (physical slots
numbered from 0) and `width` (tokens per page), and a list `events`.

Each event is an object with `op` and the fields below. IDs (`id`, `src`) are
nonempty strings. `tokens` is a nonempty list of nonnegative integers; `n` is a
nonnegative integer. Reject malformed requests, missing required fields, unknown
ops and wrong types with `ValueError` even on events that would return errors.
Booleans aren't integers. Ignore extra fields.

- `open id`: create an empty active sequence. Active and parked IDs share one
  namespace; an occupied destination gives `duplicate`.
- `fork id src n`: create an active sequence sharing the first `n` tokens of
  active **or parked** `src`. Check in order: `duplicate`, `unknown` source,
  `range` if n exceeds source length. No allocation or change to source.
- `append id tokens`: extend an active sequence. Missing ID gives `unknown`,
  parked gives `parked`.
- `park id`: retain an active sequence as an evictable prefix. Same errors as
  append. `resume id`: make a parked sequence active (`unknown` if missing,
  `active` if already active). Re-parking after resume resets parking age.
- `drop id`: forget either kind (`unknown` if absent). IDs may be reused.
- `snapshot`: report state as described below, without changing it.

A sequence maps consecutive width-sized chunks to physical pages, with only
its last chunk possibly short. Fork shares even a partial page. Each owner sees
only its logical tokens; physical data beyond its length stays intact until a
write or free. Free a page immediately when its last reference disappears.

Append left to right. Before writing a partial tail, if shared, allocate a new
page and copy only the writer's visible tail (copy-on-write); otherwise reuse
the tail. In either case discard any hidden suffix on the page being written.
Allocate further pages as needed. Always allocate the lowest free slot. Only
when none is free, evict a whole parked sequence: most **exclusive pages**
(pages with just one owner) first, ties oldest park event first. Even zero
exclusive pages qualify. Recompute after each eviction. If obtaining a tail
copy, after **each** eviction recheck sharing: if now sole owner, write in place
instead, even if a slot became free. Never evict active sequences.

If still unable to allocate, return `oom`. **All errors leave state unchanged**,
including earlier writes, allocations, evictions and parking ages in that event.

Return `{"events":[...],"state":FINAL}`. One result per event: `"ok"` or the
error string above, except successful append returns the list of evicted IDs in
order (possibly empty), and snapshot returns the state at that instant.
State is `{"seq":{ID:[LENGTH,PAGE_IDS,PARKED_BOOL],...},"blocks":[...]}`.
PAGE_IDS is in logical order. Include only occupied blocks, sorted by slot,
each `[SLOT,REFERENCE_COUNT,PHYSICAL_TOKEN_LIST]` (no padding). See
`examples.json`; run `python -m unittest test_public` and use `check`.
