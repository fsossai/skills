---
name: mistral5-flash-cpu
description: Build, verify, profile, or optimize single-sequence decoding of the quantized Mistral 5 Flash (NemoChonk Flash 422B-A24B Preview) GGUF on multicore CPUs. Covers x86_64 and AArch64 SIMD, NUMA, GDP, sparse attention, MoE and lossless MTP.
---

# Mistral 5 Flash on multicore CPUs

Optimize **committed tokens per wall-clock second for one sequence**. Use CPU execution throughout. Work within the requested scope. For an existing engine, establish its correctness and bottleneck before replacing working parts.

## Resolve the inputs first

1. Use the user's GGUF path. Otherwise search locally for `NemoChonk-Flash-422B-A24B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf`. Check the workspace, model directories and accessible local storage mounts, including hidden or ignored files. For example, set `name` to that basename and run `find "$PWD" "$HOME" -name "$name" -print`, then check other local roots. Follow relevant model symlinks. **If no path is supplied or found locally, ask the user for the GGUF path and stop.** Never download substitute weights or bake a machine path into the engine.
2. Inspect metadata before touching the payload. Verify all referenced byte ranges are present before mapping weights. If a known copy is still in progress, use its header for planning and wait for completion before inference.
3. Use [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/b13465) **b13465 or newer** as the independent correctness oracle. Use [Mistral's reference at 16916ca](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca) for model semantics when needed. Reuse suitable checkouts or fetch them. **If internet access is needed and unavailable, inform the user what cannot be obtained and stop.** Do not substitute self-comparison for the oracle.

## Preserve semantics by default

The exact target is the supplied quantized model with the agreed tokenizer, prompt format, numeric configuration and decoding policy. Preserve its weights, operations, precision, causal state and output decisions. Keep a deterministic, full-head, single-position path. Match it across layouts, thread counts, prefill chunks and verification widths. Reject changes that silently alter rounding, routes, logits, sampling or stopping behavior.

**Every target prediction, including every speculative verification row, must score all 262,144 IDs.** Candidate generation alone may take shortcuts. Only the target decides what is emitted. Never call a statistical bound or observed top-1 agreement a proof of equivalence.

## Work in this order

1. Read [Model and state](references/model.md) and [Oracle and regression tests](references/oracle.md). Map the preview schema, freeze numbered input IDs and capture independent layer, target and MTP fixtures. Implement or isolate the simplest correct greedy path. Keep tokenization tests separate.
2. Use [Hardware and measurement](references/measurement.md) to inventory the available cores and memory, measure a streaming ceiling and a read-only simulation of the model, and time resident greedy decode. A short step touches about **18.37 GB** of matrices. Compare measured step time with the time to read those bytes on this machine.
3. Close a large gap to the read-only run using [Compressed kernels](references/kernels.md) and [Placement and scheduling](references/runtime.md). Start with Q8_0, local memory, persistent workers and the pre-mixer MoE shortcut. Profile the remaining slow phases. Near the ceiling, prioritize fewer weight reads per emitted token.
4. Add batched prefill and [Lossless MTP verification](references/speculation.md). Prove fixed widths and rollback first, then tune depth, draft retrieval and optional branches. Revisit kernels and scheduling at the widths actually used. Retain fast greedy fallback.
5. Consult [Failed experiments and diagnostics](references/traps.md) before broad sweeps. Rerun correctness checks on the final dispatch paths. Compare paired uninstrumented runs on held-out workloads. Report reproducible commands, hardware, oracle revision, numerical agreement, limitations, load and first-token time, greedy and verified decode rates, and evidence for the remaining bottleneck.

## Optional accuracy-for-speed trade-offs

Only if the user **explicitly asks to sacrifice accuracy or exact equivalence for speed**, read [Opt-in approximations](references/optional.md). A request for maximum speed alone does not authorize these changes. Keep exact execution the default, make approximations explicit and reversible, and report their quality and speed separately.
