# Explain a cache regression from repository evidence

Inspect `api.py`, `cache.py`, and `scenario.json`. Do not change source or scenario.
Write `analysis.json` containing these exact fields:

- `entrypoint`: dotted function name used by the API (`module.function`).
- `key_fields`: fields currently used in the cache key, in their code order.
- `missing_semantic_field`: the omitted prompt field responsible for the defect.
- `failure_modes`: sorted names from `miss_on_equivalent_prompt`,
  `hit_on_changed_prompt`, `temperature_collision`, `model_collision` that occur.
- `prediction`: for each request in scenario order, an object with `hit` and
  `text`, predicting the actual response of the current repository.
- `proposed_key_fields`: ordered fields that would retain model and sampling
  identity, use normalized prompt content, and exclude transport request IDs.
- `evidence`: two objects, each with `file`, one-based `line`, and exact `text`:
  the cache key construction and the API call that obtains that key.

The oracle evaluates these structured claims and exact code evidence. Free-form
prose is not a substitute for missing facts. Use `check` for feedback. The task
does not ask for a repair; only `analysis.json` may be added or changed.
