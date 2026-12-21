# Installation notes for agents

Read [AGENTS.md](../AGENTS.md) and [HANDOVER](HANDOVER.md). The Qwen4 hardware, selected e12 cache6 release and ready Phase candidate are already provisioned; do not rediscover or reinstall them for a source cleanup.

Use [INSTALL](INSTALL.md), [AMD_HIP](AMD_HIP.md) and [MODELS](MODELS.md) for explicit builds and preparation. Inspect actual source/ELF/configuration and tensor roles. Keep credentials and model weights private.

New native Qwen work is text-first and arithmetic-first. Historical SAVE layouts, exact MMQ reduction order, vision and MTP1207 alternates are not compatibility gates. Own state, speculation, task quality, 350K functionality and warm continuation remain required.

Use the existing native benchmark, permanent AgentOps harness and installed lifecycle tools. Compile/link without devices is source evidence, not hardware qualification. Report unexecuted gates accurately and reuse completed gates when their runtime identity is unchanged.

Completed changes belong on pushed, clean `main`; preserve useful unfinished work in archive refs. [Inkling](INKLING.md) remains separate.
