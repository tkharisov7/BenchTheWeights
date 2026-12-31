# Autoresearch closeout · 31 December 2026

The campaign stopped during the design of R604. [R603](rounds/00603.md) was the last finalized round. [R443](rounds/00443.md) remained the incumbent with **11.4541% mean recovery** across 42 tasks and two seeds.

## Archive

- [Final decisions](results.tsv) cover 597 rounds plus the baseline. Six decisions kept a candidate, 473 discarded one and 118 recorded errors. R68–72 and R185 have no final decisions in this archive.
- [Round reports](rounds/) contain one report per finalized decision. The [progress chart](progress.svg) shows the history.
- [Development checks](development.tsv) contain 1,039 completed Codex and Neon comparisons, including transfer checks.
- [Target screens](target-screens.tsv) cover all 90 assigned targets in waves 99–128 and one additional coverage check. Of the 90 targets, 74 received a paired score. A zero seed count denotes an unmeasured target. Blank score cells indicate missing measurements. Admission refers to the next development panel. These checks can overlap other development records.

## Last three waves

The table reports development recovery on the assigned target, on the same first seed as the parent. These values are separate from the signed 42-task benchmark.

| Round | Task | Parent | Candidate | Outcome |
|---|---|---:|---:|---|
| [595](rounds/00595.md) | 03 | 35.83% | 35.83% | Also tied on 42-task development |
| [596](rounds/00596.md) | 01 | 44.12% | 44.12% | Discarded |
| [597](rounds/00597.md) | 13 | 19.08% | 0.00% | Layer allocation failed to improve the target |
| [598](rounds/00598.md) | 41 | 26.56% | 26.56% | Discarded |
| [599](rounds/00599.md) | 05 | 29.53% | 29.53% | Discarded |
| [600](rounds/00600.md) | 10 | 92.73% | 2.44% | Lost a solve |
| [601](rounds/00601.md) | 16 | 30.52% | 30.52% | Discarded |
| [602](rounds/00602.md) | 35 | 38.79% | 38.79% | Discarded |
| [603](rounds/00603.md) | 24 | — | — | Failed the CPU intact check before GPU scoring |

R597 and R600 were locally generated independent optimizers. R600 was the first step of the momentum pilot and had zero prior velocity. Its result cannot establish the effect of momentum.

## Supplemental local check

A separate local compatibility repair of the [R535](rounds/00535.md) draft on task 03 tied its parent at 35.833868% recovery in 44 calls. It made no new solve. The 1,039 author-attributed checks exclude this local diagnostic.
