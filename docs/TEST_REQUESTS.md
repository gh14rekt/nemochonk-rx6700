# Validation scope

Choose checks that establish the changed behavior.

- **Source/dependency cleanup:** configure, compile and link the retained targets; run relevant host regression tests, model/config admission and import checks. Shared dependencies also need `strata-poly` compile/link.
- **Arithmetic or state changes:** exercise the target's own deterministic output/state, accepted-prefix commit/rollback, forced rejection where relevant, STOP/reset and compatible continuation on actual hardware.
- **Production promotion:** unchanged permanent AgentOps tasks/oracles, real TTCR and native decode, own replay where relevant, working warm prefix reuse and the required long-context capacity evidence.
- **Deployment or recovery:** verify selected source/ELF/config, health/loaded state, real process cache arguments and actual warm continuation. A health endpoint alone does not prove cache reuse.

Old MMQ equality, historical reduction order, vision, MTP1207 alternates and old SAVE-format compatibility are not new Qwen4 gates. Preserve the new target's own correctness. Reuse completed gates for unchanged runtime identities.

The [permanent harness](../tools/agentops/README.md) defines task quality. [Prefix-cache qualification](PREFIX_CACHE_QUALIFICATION.md) protects the serving-cache regression. Neither CPU mocks nor a small smoke request qualifies full-model performance.

Historical results remain scoped to their original source, ELF, inputs and cache conditions. See [the goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) for what is already complete and what remains.
