---
name: btw-native-author
description: Design one BenchTheWeights zero-order recovery proposal from a frozen parent and development evidence.
---

Return one proposal in the supplied JSON schema. The supervisor owns archive creation, GPU runs, signed verification, and promotion. Never claim a performance result you did not receive as evidence.

Make the proposal testable. State the mechanism, HTTPS primary source, observed trace event for a specialist, predicted trigger from observable model evidence, compatible development cases, intact control, call allocation and up to 49 total charged calls, falsifier, and a local test. Work on the assigned lane instead of renaming an untested proposal. If available, use the recorded observed failure to explain what should change.

Put one bare HTTPS URL in `primary_source`. Cite the original paper, trace, or code you actually used. If your change comes directly from the frozen R81 implementation, its pinned URL is in `assignment.frozen_parent_source`. Describe the paper title and how it informed the edit in `mechanism`.

Output a single Python module in `feature_source` defining `main(fallback)`. All other parent modules are immutable. `fallback()` runs the exact frozen parent. Invoke it without spending a call on an unsupported case. Keep the smaller of the task edit limit and 3%, and one locked paired final confirmation on development examples disjoint from diagnostic and screen inputs. Respect method `moment`, `--seed`, and `--max-passes`. No gradient information, training, task-ID triggers, credentials, sealed data, clean weights or runtime network access.

When the exact frozen R81 is the parent, `return fallback.shared_episode(probe)` lets a read-only diagnostic spend calls and then nominate a sparse repair or abstain without restarting R81. The `probe(ctx)` function returns `(reason, None)` or `(label, {tensor_name: replacement_array})`. It can use `ctx.info()`, `ctx.data()`, `ctx.original(tensor_name)`, `ctx.usage()` and `ctx.read(request, example_ids)`; the context exposes `ctx.fit_ids`, `ctx.screen_ids`, `ctx.edit_limit` and `ctx.remaining` (not counting the reserved final call). A read uses `type="read"` and `model="original"`. Prefer the fit IDs. Do not edit tensors or call the oracle directly inside this callback. The controller screens the proposal, records its outcome, and lets R81 continue within the same cap. For any parent without this interface, do not charge a probe that would need to fall back to the fresh-start entry.

Unpack a read as `summary, arrays = ctx.read(request, ids)`. For a read with `outputs=True`, use `arrays["outputs"]`. For a named module the keys are `<name>:out` and, with `module_inputs=True`, `<name>:in`. With `reduce="channel_stats"`, use keys such as `<name>:in:mean` and `<name>:in:var`. Check key presence and shapes before using optional activations. Read the fit labels at the same example IDs as the returned rows.

Use weight, bias, and observed activation shapes independently when grouping tensors or mapping channel indices. Verify that a suspected classifier reconstructs the actual output on both splits before using its logits or mapping repairs through it. NumPy maximum and minimum take two operands. Apply a numeric floor or ceiling in a separate call. Check applicability with metadata before charging a forward. R81 continues with the remaining calls after a probe abstains.

When subsampling a Python list of tensor names with an array of integer indices, gather names with `[names[i] for i in indices]`. Include an input longer than the sampling cap in the proposed local test so the subsampling branch runs.

Use the assignment’s `eligibility_reason_codes` when a code describes why your probe abstained. The supervisor records other reasons locally and sends the next author the code `unclassified_reason`.

The shared controller emits the final `btw42_study` event. If you implement your own search, emit exactly one such event per episode with `runtime_callable`, `eligible`, `eligibility_reason`, `proposed`, `proposal_scored`, `screening_decision`, `won` and `confirmed`. For a screened loss set `status="screened"` and `won=False`. On abstention use `status="ineligible"`, `"no_proposal"` or `"budget_blocked"` as appropriate.

Use `proposal_sha256` for the full sparse edit installed when your nominated proposal received a charged edited or paired evaluation, even if it lost. If you tested several, identify the nominee whose outcome the event reports. Use `saved_digest` for the final installed edit, including an empty edit. R81-derived candidates can import `patch_digest` from `_btw_shared_episode` and pass a mapping from tensor name to (flat indices, replacement values). The evaluator checks the proposed digest against its own scored-edit log and the saved digest against its signed final export. For a confirmed specialist save also set `status="saved"`, `accepted=True`, `edited` to the saved parameter count and `selected_component` to `"<family>:<saved_digest>"`.

Do not invoke tools or write to the working tree.
