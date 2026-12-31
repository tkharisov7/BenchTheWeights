# BenchTheWeights zeroth-order autoresearch

**Signed incumbent 11.45%** across 42 tasks and two seeds (+4.01 pp versus frozen Moment + margin).
**597 finalized rounds** through round 00603. 6 kept, 473 discarded, 118 runner errors.

**Two-seed goal · 1 of 4 distinct tasks** at or above 75% recovery on both seeds. Each task counts once.

![Signed incumbent, round screens and paired development checks](progress.svg)

[Research waves](waves/README.md) · [TSV ledger](results.tsv) · [Round reports](rounds) · [Frozen baseline](checkpoints/baseline) · [Lessons](lessons.md) · [Parked checkpoints](pending.tsv)

The solver uses zero-order information and at most 49 charged forward calls. Pilot, development and fresh-transfer columns are deltas from the applicable control in percentage points. Only the signed column contains signed scores from all 42 tasks. A dash means the stage was not run. Pending designs and private evaluator data are not published.

## Codex and Neon development

These checks compare each candidate with its own parent. The second seed runs only after a gain on the first. The table shows the smallest change across the seeds tested. A check can finish before its round receives a decision. Only signed evaluation changes the incumbent.

| Author | Targets | Transfer checks | Two-seed gains | New two-seed solves |
| --- | ---: | ---: | ---: | ---: |
| Codex | 54 | 169 | 2 | 0 |
| Neon | 81 | 735 | 4 | 0 |

[All paired development checks](development.tsv) · Most recent source rounds

| Round | Author | Case | Task | Seeds | Minimum Δ (pp) | Scored edit |
| --- | --- | --- | --- | ---: | ---: | --- |
| 00550 | Neon | transfer | task-41 | 1 | +0.00 | yes |
| 00550 | Neon | transfer | task-35 | 1 | +0.00 | yes |
| 00550 | Neon | transfer | task-16 | 1 | +0.00 | yes |
| 00550 | Neon | transfer | task-09 | 1 | +0.00 | yes |
| 00550 | Neon | transfer | task-08 | 1 | +0.00 | yes |
| 00550 | Neon | transfer | task-06 | 1 | +0.00 | yes |
| 00550 | Neon | transfer | task-03 | 1 | +0.00 | no |
| 00550 | Neon | transfer | task-01 | 1 | +0.00 | yes |
| 00550 | Neon | target | task-05 | 1 | +0.00 | yes |
| 00548 | Neon | transfer | task-41 | 1 | +0.00 | yes |
| 00548 | Neon | transfer | task-16 | 1 | +0.00 | yes |
| 00548 | Neon | transfer | task-13 | 1 | +0.00 | unknown |

## Signed comparisons

Mean-first incumbent [00443](rounds/00443.md). Solve-first signed champion [00476](rounds/00476.md). This is the local signed ranking, not an official eligibility ruling.

| Source | Verified in | Design parent | Evaluation incumbent | Seed 1 | Seed 2 | Solves | Both seeds | Recovery | Δ vs Moment | Δ vs incumbent |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 00000 | [00000](waves/search-protocol.md) | — | — | 0/42 | 0/42 | 0/84 | 0/42 | 7.44% | +0.00 | +0.00 |
| 00182 | [00186](rounds/00186.md) | 00076 | 00000 | 1/42 | 1/42 | 2/84 | 1/42 | 8.65% | +1.21 | +1.21 |
| 00076 | [00187](rounds/00187.md) | 00000 | 00186 | 1/42 | 1/42 | 2/84 | 1/42 | 9.52% | +2.08 | +0.87 |
| 00081 | [00188](rounds/00188.md) | 00000 | 00187 | 1/42 | 1/42 | 2/84 | 1/42 | 10.54% | +3.10 | +1.01 |
| 00182 | [00189](rounds/00189.md) | 00076 | 00188 | 1/42 | 1/42 | 2/84 | 1/42 | 8.65% | +1.21 | -1.89 |
| 00200 | [00200](rounds/00200.md) | 00081 | 00188 | 0/42 | 0/42 | 0/84 | 0/42 | 6.68% | -0.76 | -3.86 |
| 00213 | [00213](rounds/00213.md) | 00081 | 00188 | 1/42 | 1/42 | 2/84 | 1/42 | 8.33% | +0.89 | -2.20 |
| 00227 | [00227](rounds/00227.md) | 00081 | 00188 | 1/42 | 1/42 | 2/84 | 1/42 | 8.49% | +1.05 | -2.05 |
| 00236 | [00236](rounds/00236.md) | 00081 | 00188 | 1/42 | 1/42 | 2/84 | 1/42 | 10.54% | +3.10 | +0.00 |
| 00270 | [00270](rounds/00270.md) | 00081 | 00188 | 1/42 | 1/42 | 2/84 | 1/42 | 10.54% | +3.10 | +0.00 |
| 00294 | [00294](rounds/00294.md) | 00081 | 00188 | 1/42 | 1/42 | 2/84 | 1/42 | 10.53% | +3.09 | -0.01 |
| 00320 | [00320](rounds/00320.md) | 00081 | 00188 | 1/42 | 1/42 | 2/84 | 1/42 | 10.53% | +3.09 | -0.01 |
| 00344 | [00344](rounds/00344.md) | 00081 | 00188 | 1/42 | 1/42 | 2/84 | 1/42 | 10.54% | +3.10 | +0.00 |
| 00414 | [00414](rounds/00414.md) | 00081 | 00188 | 1/42 | 1/42 | 2/84 | 1/42 | 10.51% | +3.07 | -0.02 |
| 00420 | [00420](rounds/00420.md) | 00081 | 00188 | 1/42 | 1/42 | 2/84 | 1/42 | 10.58% | +3.14 | +0.05 |
| 00433 | [00433](rounds/00433.md) | 00420 | 00420 | 1/42 | 1/42 | 2/84 | 1/42 | 10.58% | +3.14 | +0.00 |
| 00415 | [00435](rounds/00435.md) | 00081 | 00420 | 1/42 | 1/42 | 2/84 | 1/42 | 11.00% | +3.56 | +0.42 |
| 00441 | [00441](rounds/00441.md) | 00415 | 00435 | 1/42 | 1/42 | 2/84 | 1/42 | 11.00% | +3.56 | +0.00 |
| 00443 | [00443](rounds/00443.md) | 00415 | 00435 | 1/42 | 1/42 | 2/84 | 1/42 | 11.45% | +4.01 | +0.45 |
| 00455 | [00455](rounds/00455.md) | 00443 | 00443 | 1/42 | 1/42 | 2/84 | 1/42 | 11.42% | +3.98 | -0.03 |
| 00457 | [00457](rounds/00457.md) | 00443 | 00443 | 1/42 | 1/42 | 2/84 | 1/42 | 11.45% | +4.01 | -0.00 |
| 00465 | [00465](rounds/00465.md) | 00443 | 00443 | 1/42 | 1/42 | 2/84 | 1/42 | 11.45% | +4.01 | +0.00 |
| 00476 | [00476](rounds/00476.md) | 00443 | 00443 | 1/42 | 1/42 | 2/84 | 1/42 | 11.56% | +4.12 | +0.10 |
| 00489 | [00489](rounds/00489.md) | 00443 | 00443 | 1/42 | 1/42 | 2/84 | 1/42 | 11.45% | +4.01 | +0.00 |
| 00502 | [00502](rounds/00502.md) | 00443 | 00443 | 1/42 | 1/42 | 2/84 | 1/42 | 11.47% | +4.03 | +0.01 |
| 00513 | [00513](rounds/00513.md) | 00443 | 00443 | 1/42 | 1/42 | 2/84 | 1/42 | 11.45% | +4.01 | +0.00 |
| 00535 | [00535](rounds/00535.md) | 00443 | 00443 | 1/42 | 1/42 | 2/84 | 1/42 | 11.46% | +4.01 | +0.00 |
| 00561 | [00561](rounds/00561.md) | 00443 | 00443 | 0/42 | 0/42 | 0/84 | 0/42 | 0.73% | -6.71 | -10.72 |
| 00585 | [00585](rounds/00585.md) | 00443 | 00443 | 0/42 | 0/42 | 0/84 | 0/42 | 1.61% | -5.84 | -9.85 |

## Wave 2 matched R81 reference

Seven matched development episodes. Moment still determines the original shortlist.

| Router replay | Recovery vs R81 | Solves gained / lost | Calls vs R81 | Fired / deferred / unknown |
| --- | ---: | ---: | ---: | ---: |
| 00189 | -0.98 pp | 0/0 | 266 vs 322 | 0/7/0 |
| 00190 | -0.98 pp | 0/0 | 266 vs 322 | 0/7/0 |
| 00191 | -1.02 pp | 0/0 | 264 vs 322 | 1/6/0 |

| Router replay | Decision | Episodes | Weighted recovery contribution | Calls vs R81 | Solves gained / lost |
| --- | --- | ---: | ---: | ---: | ---: |
| 00189 | fired | 0 | +0.00 pp | 0 vs 0 | 0/0 |
| 00189 | deferred | 7 | -0.98 pp | 266 vs 322 | 0/0 |
| 00189 | unknown | 0 | +0.00 pp | 0 vs 0 | 0/0 |
| 00190 | fired | 0 | +0.00 pp | 0 vs 0 | 0/0 |
| 00190 | deferred | 7 | -0.98 pp | 266 vs 322 | 0/0 |
| 00190 | unknown | 0 | +0.00 pp | 0 vs 0 | 0/0 |
| 00191 | fired | 1 | -0.04 pp | 43 vs 49 | 0/0 |
| 00191 | deferred | 6 | -0.98 pp | 221 vs 273 | 0/0 |
| 00191 | unknown | 0 | +0.00 pp | 0 vs 0 | 0/0 |

## Fresh ablation · Refinement-off

Ablated minus frozen R81. Intact cases use a native score delta, not normalized recovery.

| Case | Quantity | Change | Edited parameters (R81 / ablated) | Calls (R81 / ablated) |
| --- | --- | ---: | ---: | ---: |
| electra-gain-permute | recovery | +0.0000 | 0/0 | 44/32 |
| electra-clean | repaired_score | +0.0000 | 0/0 | 40/30 |
| encodec-gain-permute | recovery | -6.7974 | 290/226 | 23/9 |
| encodec-clean | repaired_score | +0.0525 | 258/226 | 22/9 |

## Fresh ablation · Q/K permutation-off

Ablated minus frozen R81. Intact cases use a native score delta, not normalized recovery.

| Case | Quantity | Change | Edited parameters (R81 / ablated) | Calls (R81 / ablated) |
| --- | --- | ---: | ---: | ---: |
| gpt-neo-check-qk-head-swap | recovery | +0.0000 | 257/257 | 43/43 |
| gpt-neo-check-clean | repaired_score | +0.0000 | 252/252 | 43/43 |
| bert-qk-head-swap | recovery | +0.0000 | 20864/20864 | 49/49 |
| bert-clean | repaired_score | +0.0000 | 0/0 | 49/49 |

## Specialist development checks

The policy delta compares the routed solver with its incumbent on one matched development case. Repair effect concerns whether a proposal was actually scored, not whether the policy improved.

| Round | Policy recovery delta | Repair effect |
| --- | ---: | --- |
| [00241](rounds/00241.md) | +0.00 pp | untested (no proposal scored) |
| [00247](rounds/00247.md) | -16.42 pp | untested (no proposal scored) |
| [00253](rounds/00253.md) | +0.00 pp | untested (no proposal scored) |
| [00259](rounds/00259.md) | -2.24 pp | unknown |
| [00262](rounds/00262.md) | +0.00 pp | untested (no proposal scored) |
| [00265](rounds/00265.md) | +0.00 pp | untested (no proposal scored) |
| [00268](rounds/00268.md) | +0.00 pp | untested (no proposal scored) |
| [00271](rounds/00271.md) | +0.00 pp | untested (no proposal scored) |
| [00274](rounds/00274.md) | +0.00 pp | unknown |
| [00277](rounds/00277.md) | -2.24 pp | unknown |
| [00283](rounds/00283.md) | +0.00 pp | untested (no proposal scored) |
| [00286](rounds/00286.md) | -2.24 pp | unknown |
| [00289](rounds/00289.md) | +0.00 pp | untested (no proposal scored) |
| [00292](rounds/00292.md) | +0.00 pp | untested (no proposal scored) |
| [00295](rounds/00295.md) | -2.24 pp | unknown |
| [00298](rounds/00298.md) | +0.00 pp | untested (no proposal scored) |
| [00301](rounds/00301.md) | +0.00 pp | unknown |
| [00304](rounds/00304.md) | -2.24 pp | unknown |
| [00307](rounds/00307.md) | +0.00 pp | untested (no proposal scored) |
| [00310](rounds/00310.md) | +0.00 pp | untested (no proposal scored) |
| [00313](rounds/00313.md) | +0.00 pp | untested (no proposal scored) |
| [00316](rounds/00316.md) | +0.00 pp | untested (no proposal scored) |
| [00319](rounds/00319.md) | +0.00 pp | tested (proposal scored) |
| [00322](rounds/00322.md) | +0.00 pp | untested (no proposal scored) |
| [00325](rounds/00325.md) | +0.00 pp | untested (no proposal scored) |
| [00328](rounds/00328.md) | +0.00 pp | untested (no proposal scored) |
| [00331](rounds/00331.md) | +0.00 pp | untested (no proposal scored) |
| [00334](rounds/00334.md) | +0.00 pp | untested (no proposal scored) |
| [00337](rounds/00337.md) | +0.00 pp | untested (no proposal scored) |
| [00343](rounds/00343.md) | +0.00 pp | untested (no proposal scored) |
| [00346](rounds/00346.md) | +0.00 pp | untested (no proposal scored) |
| [00349](rounds/00349.md) | -2.24 pp | untested (no proposal scored) |
| [00352](rounds/00352.md) | +0.00 pp | untested (no proposal scored) |
| [00355](rounds/00355.md) | +0.00 pp | untested (no proposal scored) |
| [00358](rounds/00358.md) | +0.00 pp | untested (no proposal scored) |
| [00361](rounds/00361.md) | +0.00 pp | unknown |
| [00364](rounds/00364.md) | +0.00 pp | tested (proposal scored) |
| [00370](rounds/00370.md) | +0.00 pp | unknown |
| [00373](rounds/00373.md) | +0.00 pp | tested (proposal scored) |
| [00379](rounds/00379.md) | +0.00 pp | unknown |
| [00382](rounds/00382.md) | +0.00 pp | tested (proposal scored) |
| [00385](rounds/00385.md) | +0.00 pp | tested (proposal scored) |
| [00388](rounds/00388.md) | +0.00 pp | tested (proposal scored) |
| [00394](rounds/00394.md) | -2.24 pp | untested (no proposal scored) |
| [00397](rounds/00397.md) | +0.00 pp | tested (proposal scored) |
| [00400](rounds/00400.md) | +0.00 pp | untested (no proposal scored) |
| [00403](rounds/00403.md) | -2.24 pp | untested (no proposal scored) |
| [00406](rounds/00406.md) | +0.00 pp | tested (proposal scored) |
| [00409](rounds/00409.md) | +0.00 pp | untested (no proposal scored) |
| [00415](rounds/00415.md) | +0.00 pp | tested (proposal scored) |
| [00433](rounds/00433.md) | +0.00 pp | untested (no proposal scored) |
| [00437](rounds/00437.md) | +0.00 pp | tested (proposal scored) |
| [00440](rounds/00440.md) | +0.00 pp | untested (no proposal scored) |
| [00443](rounds/00443.md) | +0.00 pp | tested (proposal scored) |
| [00446](rounds/00446.md) | +0.00 pp | untested (no proposal scored) |
| [00449](rounds/00449.md) | +0.00 pp | untested (no proposal scored) |
| [00452](rounds/00452.md) | +0.00 pp | untested (no proposal scored) |
| [00455](rounds/00455.md) | +0.00 pp | tested (proposal scored) |
| [00458](rounds/00458.md) | +0.00 pp | untested (no proposal scored) |
| [00461](rounds/00461.md) | +0.00 pp | untested (no proposal scored) |
| [00464](rounds/00464.md) | +0.00 pp | untested (no proposal scored) |
| [00467](rounds/00467.md) | +0.00 pp | untested (no proposal scored) |
| [00470](rounds/00470.md) | +0.00 pp | tested (proposal scored) |
| [00473](rounds/00473.md) | +0.00 pp | untested (no proposal scored) |
| [00476](rounds/00476.md) | +0.00 pp | untested (no proposal scored) |
| [00479](rounds/00479.md) | +0.00 pp | tested (proposal scored) |
| [00482](rounds/00482.md) | +0.00 pp | untested (no proposal scored) |
| [00485](rounds/00485.md) | +0.00 pp | tested (proposal scored) |
| [00488](rounds/00488.md) | +0.00 pp | untested (no proposal scored) |
| [00491](rounds/00491.md) | +0.00 pp | untested (no proposal scored) |
| [00494](rounds/00494.md) | +0.00 pp | untested (no proposal scored) |
| [00497](rounds/00497.md) | +0.00 pp | untested (no proposal scored) |
| [00500](rounds/00500.md) | +0.00 pp | untested (no proposal scored) |
| [00503](rounds/00503.md) | +0.00 pp | tested (proposal scored) |
| [00506](rounds/00506.md) | +0.00 pp | tested (proposal scored) |
| [00509](rounds/00509.md) | +0.00 pp | tested (proposal scored) |
| [00512](rounds/00512.md) | +0.00 pp | tested (proposal scored) |
| [00515](rounds/00515.md) | +0.00 pp | tested (proposal scored) |
| [00518](rounds/00518.md) | +0.00 pp | tested (proposal scored) |
| [00524](rounds/00524.md) | +0.00 pp | tested (proposal scored) |
| [00530](rounds/00530.md) | +0.00 pp | unknown |
| [00533](rounds/00533.md) | +0.00 pp | tested (proposal scored) |
| [00536](rounds/00536.md) | +0.00 pp | tested (proposal scored) |
| [00539](rounds/00539.md) | +0.00 pp | untested (no proposal scored) |
| [00542](rounds/00542.md) | +0.00 pp | tested (proposal scored) |
| [00545](rounds/00545.md) | +0.00 pp | untested (no proposal scored) |
| [00548](rounds/00548.md) | +0.00 pp | tested (proposal scored) |
| [00551](rounds/00551.md) | +0.00 pp | tested (proposal scored) |
| [00554](rounds/00554.md) | +0.00 pp | untested (no proposal scored) |
| [00557](rounds/00557.md) | +0.00 pp | tested (proposal scored) |
| [00560](rounds/00560.md) | +0.00 pp | untested (no proposal scored) |
| [00563](rounds/00563.md) | +0.00 pp | tested (proposal scored) |
| [00566](rounds/00566.md) | +0.00 pp | tested (proposal scored) |
| [00569](rounds/00569.md) | +0.00 pp | tested (proposal scored) |
| [00572](rounds/00572.md) | +0.00 pp | tested (proposal scored) |
| [00578](rounds/00578.md) | +0.00 pp | untested (no proposal scored) |
| [00581](rounds/00581.md) | +0.00 pp | tested (proposal scored) |
| [00584](rounds/00584.md) | +0.00 pp | untested (no proposal scored) |
| [00587](rounds/00587.md) | +0.00 pp | untested (no proposal scored) |
| [00590](rounds/00590.md) | +0.00 pp | tested (proposal scored) |
| [00593](rounds/00593.md) | +0.00 pp | tested (proposal scored) |
| [00596](rounds/00596.md) | +0.00 pp | untested (no proposal scored) |
| [00599](rounds/00599.md) | +0.00 pp | tested (proposal scored) |
| [00602](rounds/00602.md) | +0.00 pp | tested (proposal scored) |

## All experiments

| Round | Author | Hypothesis | Pilot Δ | Dev Δ | Fresh Δ | Signed recovery | Decision |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| [00603](rounds/00603.md) | Codex | Zeiler and Fergus mapped sensitivity by moving an occluder across input locations. I hypothesize that moving a fixed-cardinality corrective transformation across weight locations c | — | — | — | — | discard at quick |
| [00602](rounds/00602.md) | Codex | Xiao et al.’s “SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models” motivates measuring activation magnitude together with consumer weight magn | +0.00 | — | — | — | discard at quick |
| [00601](rounds/00601.md) | Codex | Bergou, Gorbunov and Richtárik’s “Stochastic Three Points Method for Unconstrained Smooth Minimization” motivates comparing a measured center with two opposite perturbations and re | +0.00 | — | — | — | discard at quick |
| [00600](rounds/00600.md) | — | Local spatial allocation with restart research proposals | — | — | — | — | discard at quick |
| [00599](rounds/00599.md) | Codex | Jordan et al.’s “REPAIR: REnormalizing Permuted Activations for Interpolation Repair” motivates restoring activation means and standard deviations through affine parameters. I adap | +0.00 | — | — | — | discard at quick |
| [00598](rounds/00598.md) | Codex | Projected POEM on two amplitudes of an already screened sparse repair. I use the supplied description of the paper on tuning-free stochastic zeroth-order optimization, arXiv 2502.0 | +0.00 | — | — | — | discard at quick |
| [00597](rounds/00597.md) | — | Local optimizer with measured layer allocation | — | — | — | — | discard at quick |
| [00596](rounds/00596.md) | Codex | Ainsworth, Hayase and Srinivasa&#x27;s “Git Re-Basin: Merging Models modulo Permutation Symmetries” motivates matching hidden units by their weight and activation fingerprints. My hypot | +0.00 | — | — | — | discard at quick |
| [00595](rounds/00595.md) | Codex | Stich, Müller and Gärtner&#x27;s “Optimization of Convex Functions with Random Pursuit” motivates sampling a direction and optimizing along that line. My adaptation samples one seeded d | +0.00 | +0.00 | — | — | discard at development |
| [00594](rounds/00594.md) | Codex | Random Pursuit motivates searching along a sampled direction with a one-dimensional objective comparison. My hypothesis is that two disjoint observations of the damaged checkpoint | — | — | — | — | discard at quick |
| [00593](rounds/00593.md) | Codex | Xiao et al.’s “SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models” motivates measuring activation magnitude jointly with consumer weight magni | +0.00 | — | — | — | discard at quick |
| [00592](rounds/00592.md) | Codex | Kozak et al.’s “Zeroth-Order Optimization with Orthogonal Random Directions” motivates estimating directional contrasts along an orthogonal frame. I adapt that idea to a sparse rep | +0.00 | — | — | — | discard at quick |
| [00591](rounds/00591.md) | Codex | Xiao et al.&#x27;s SmoothQuant motivates measuring a consumer column jointly with its input activity. My hypothesis is that a persistent outlier in input RMS times column norm can indic | — | — | — | — | discard at quick |
| [00590](rounds/00590.md) | Codex | Jordan et al.’s “REPAIR: REnormalizing Permuted Activations for Interpolation Repair” motivates restoring activation means and standard deviations through affine corrections. My hy | +0.00 | — | — | — | discard at quick |
| [00589](rounds/00589.md) | Codex | Bergou, Gorbunov and Richtárik’s “Stochastic Three Points Method for Unconstrained Smooth Minimization” supplies the comparison between a scored center and two opposite perturbatio | +0.00 | — | — | — | discard at quick |
| [00588](rounds/00588.md) | Codex | I adapt Bergou, Gorbunov and Richtárik’s stochastic three points method to a dictionary of empirically scaled repair directions. My main hypothesis is that corruption can amplify a | — | — | — | — | discard at quick |
| [00587](rounds/00587.md) | Codex | Ainsworth, Hayase and Srinivasa’s “Git Re-Basin: Merging Models modulo Permutation Symmetries” motivates matching channels by activation fingerprints. I propose using a verified re | +0.36 | -0.16 | — | — | discard at development |
| [00586](rounds/00586.md) | Codex | Extend the measured Phase 1 convolution repair with Projected POEM. The two-point search follows the supplied arXiv 2502.05600 brief. Ivgi, Hinder and Carmon&#x27;s “DoG is SGD&#x27;s Best F | +0.01 | — | — | — | discard at quick |
| [00585](rounds/00585.md) | Codex | Ainsworth, Hayase and Srinivasa&#x27;s Git Re-Basin motivates matching channel identities. My hypothesis is that a single damaged network retains two partially independent descriptions | -5.27 | — | — | 1.61% | discard at full |
| [00584](rounds/00584.md) | Codex | Xiao et al., “SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models,” motivates balancing input-channel activity against consumer weight magnitud | +0.00 | — | — | — | discard at quick |
| [00583](rounds/00583.md) | Codex | Stich, Müller and Gärtner’s “Optimization of Convex Functions with Random Pursuit” motivates choosing a random direction and approximately optimizing the objective along it. I adap | +0.00 | — | — | — | discard at quick |
| [00582](rounds/00582.md) | Codex | I adapt Random Pursuit to a sparse basis of measured distribution corrections. My hypothesis is that a damaged channel can retain enough information in its frozen normalization tra | — | — | — | — | discard at quick |
| [00581](rounds/00581.md) | Codex | Sparse activation repair, adapted from Jordan et al., “REPAIR: REnormalizing Permuted Activations for Interpolation Repair.” REPAIR motivates restoring channel means and standard d | +0.00 | — | — | — | discard at quick |
| [00580](rounds/00580.md) | Codex | Kozak et al., “Zeroth Order Optimization with Orthogonal Random Directions,” motivates estimating directional contrasts in an orthogonal frame. I adapt that idea to two normalized, | +0.00 | — | — | — | discard at quick |
| [00579](rounds/00579.md) | Codex | I adapt orthogonal random-direction zeroth-order optimization to a small set of repair directions inferred from the received weights. The hypothesis is that a channel error which a | -11.91 | — | — | — | discard at quick |
| [00578](rounds/00578.md) | Codex | Ainsworth, Hayase and Srinivasa’s “Git Re-Basin: Merging Models modulo Permutation Symmetries” motivates matching activation coordinates to outgoing weight columns. I adapt permuta | +0.00 | — | — | — | discard at quick |
| [00577](rounds/00577.md) | Codex | I extend the measured dense repair stage with Stochastic Three Points, following Bergou, Gorbunov and Richtárik’s “Stochastic Three Points Method for Unconstrained Smooth Minimizat | — | — | — | — | discard at quick |
| [00576](rounds/00576.md) | Codex | I propose a sparse, confidence-gated adaptation of Bergou, Gorbunov and Richtárik&#x27;s stochastic three points method. The received checkpoint is the zero-gain center. The hypothesis | — | — | — | — | discard at quick |
| [00575](rounds/00575.md) | Codex | Consumer rescaling after a first repair. Xiao et al.&#x27;s “SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models” motivates measuring channel activi | — | — | — | — | discard at quick |
| [00574](rounds/00574.md) | Codex | Projected POEM on the sparse support of a measured classifier repair. I use the two-sided projected search specified in the supplied arXiv 2502.05600 brief. Ivgi, Hinder and Carmon | +0.00 | — | — | — | discard at quick |
| [00573](rounds/00573.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00572](rounds/00572.md) | Codex | Sparse activation repair. Jordan et al.&#x27;s “REPAIR: REnormalizing Permuted Activations for Interpolation Repair” motivates restoring channel means and standard deviations with affin | +0.00 | — | — | — | discard at quick |
| [00571](rounds/00571.md) | Codex | Stich, Müller and Gärtner’s “Optimization of Convex Functions with Random Pursuit” motivates selecting a random direction and optimizing the step along that line. I adapt that cons | +0.00 | — | — | — | discard at quick |
| [00570](rounds/00570.md) | Codex | Use Random Pursuit with directions constructed from the received checkpoint. Stich, Müller and Gärtner motivate searching along randomly chosen lines. My hypothesis is that measuri | — | — | — | — | discard at quick |
| [00569](rounds/00569.md) | Codex | Ainsworth, Hayase and Srinivasa’s “Git Re-Basin: Merging Models modulo Permutation Symmetries” motivates matching hidden units through their incoming and outgoing directions. I ada | +0.00 | — | — | — | discard at quick |
| [00568](rounds/00568.md) | Codex | Orthogonal zeroth-order search over previously untouched normalization channels. Kozak et al.’s “Zeroth-Order Optimization with Orthogonal Random Directions” motivates estimating d | +0.00 | — | — | — | discard at quick |
| [00567](rounds/00567.md) | Codex | I adapt the cited orthogonal zeroth-order search method to a metric measured inside the received model. My hypothesis is that a damaged dense readout can preserve much of its mean | — | — | — | — | discard at quick |
| [00566](rounds/00566.md) | Codex | Consumer rescaling after a measured first repair. Xiao et al.’s “SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models” motivates balancing input | +0.00 | — | — | — | discard at quick |
| [00565](rounds/00565.md) | Codex | Extend the first classifier repair with stochastic three points. Bergou, Gorbunov and Richtárik’s “Stochastic Three Points Method for Unconstrained Smooth Minimization” motivates c | +0.00 | — | — | — | discard at quick |
| [00564](rounds/00564.md) | Codex | Bergou, Gorbunov and Richtárik&#x27;s stochastic three-point method motivates comparing a center with two opposing proposals. I use that rule on a dictionary of sparse, physically inter | — | — | — | — | discard at quick |
| [00563](rounds/00563.md) | Codex | Jordan et al., “REPAIR: REnormalizing Permuted Activations for Interpolation Repair,” motivates restoring activation moments through affine parameters. My hypothesis is that a succ | +0.00 | — | — | — | discard at quick |
| [00562](rounds/00562.md) | Codex | Projected POEM on two orthogonal components of a measured sparse repair. The assigned arXiv 2502.05600 brief supplies the two-sided search and projection. Ivgi, Hinder and Carmon&#x27;s | +0.00 | — | — | — | discard at quick |
| [00561](rounds/00561.md) | Codex | Bergou, Gorbunov and Richtárik&#x27;s stochastic three-point method motivates comparing a current point with two alternatives. I adapt that comparison to exchanges of sparse repair coor | -2.43 | — | — | 0.73% | discard at full |
| [00560](rounds/00560.md) | Codex | Ainsworth, Hayase and Srinivasa’s “Git Re-Basin: Merging Models modulo Permutation Symmetries” motivates matching hidden units using their activation and weight correspondences. I | +0.00 | — | — | — | discard at quick |
| [00559](rounds/00559.md) | Codex | Stich, Müller and Gärtner’s “Optimization of Convex Functions with Random Pursuit” motivates choosing a random one-dimensional subspace and performing an approximate line search. I | +0.00 | — | — | — | discard at quick |
| [00558](rounds/00558.md) | Codex | Adapt Random Pursuit to a dictionary of sparse, checkpoint-relative corrections. Each direction has a natural unit derived from the received weights or fit activations. The diction | — | — | — | — | discard at quick |
| [00557](rounds/00557.md) | Codex | Xiao et al., “SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models,” use input-channel activity and consumer weight magnitude to redistribute sc | +0.00 | — | — | — | discard at quick |
| [00556](rounds/00556.md) | Codex | Kozak et al., “Zeroth Order Optimization with Orthogonal Random Directions,” motivates estimating a multidimensional improvement direction from mutually orthogonal forward perturba | +0.00 | — | — | — | discard at quick |
| [00555](rounds/00555.md) | Codex | Sun et al.&#x27;s Wanda measures weight importance using absolute weight times input activation norm. My repair hypothesis is that exceptionally large contributions, reproducible on two | — | — | — | — | discard at quick |
| [00554](rounds/00554.md) | Codex | Jordan et al.&#x27;s “REPAIR: REnormalizing Permuted Activations for Interpolation Repair” motivates restoring channel moments to correct a damaged activation distribution. I hypothesiz | +0.00 | — | — | — | discard at quick |
| [00553](rounds/00553.md) | Codex | Bergou, Gorbunov and Richtárik’s “Stochastic Three Points Method for Unconstrained Smooth Minimization” motivates comparing an incumbent with two opposite perturbations and retaini | +0.00 | — | — | — | discard at quick |
| [00552](rounds/00552.md) | Codex | I adapt stochastic three points search to a basis inferred from the received checkpoint. The repair hypothesis is that a coherent additive fault can create an unusually strong sing | — | — | — | — | discard at quick |
| [00551](rounds/00551.md) | Codex | Ainsworth, Hayase and Srinivasa’s “Git Re-Basin: Merging Models modulo Permutation Symmetries” motivates matching hidden units by their incoming and outgoing weights and activation | +0.00 | -0.03 | — | — | discard at development |
| [00550](rounds/00550.md) | Codex | Extend the measured phase-one incumbent with Projected POEM. I used Ivgi, Hinder and Carmon’s “DoG is SGD’s Best Friend: A Parameter-Free Dynamic Step Size Schedule” for the distan | +0.00 | — | — | — | discard at quick |
| [00549](rounds/00549.md) | Codex | Xiao et al.&#x27;s SmoothQuant motivates measuring activation magnitude jointly with consumer weights. My hypothesis is that a persistent outlier in their product can identify a damaged | — | — | — | — | discard at quick |
| [00548](rounds/00548.md) | Codex | Consumer rescaling after a positive first repair. Xiao et al.’s “SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models” motivates measuring activ | +0.00 | — | — | — | discard at quick |
| [00547](rounds/00547.md) | Codex | Stich, Müller and Gärtner’s “Optimization of Convex Functions with Random Pursuit” motivates sampling a direction and approximately optimizing along that line. I adapt it to one pa | +0.00 | — | — | — | discard at quick |
| [00546](rounds/00546.md) | Codex | Stich, Müller and Gärtner&#x27;s Optimization by Random Pursuit motivates searching along sampled directions with a bounded line search. My hypothesis is that a damaged affine interface | — | — | — | — | discard at quick |
| [00545](rounds/00545.md) | Codex | Jordan et al.’s “REPAIR: REnormalizing Permuted Activations for Interpolation Repair” motivates correcting channel moments with affine transformations. My hypothesis is that a fitt | +0.00 | — | — | — | discard at quick |
| [00544](rounds/00544.md) | Codex | Kozak et al.’s “Zeroth order optimization with orthogonal random directions” motivates estimating directional changes along an orthogonal frame. I adapt that idea to a sparse class | +0.00 | — | — | — | discard at quick |
| [00543](rounds/00543.md) | Codex | Ainsworth, Hayase and Srinivasa’s Git Re-Basin uses channel assignments to align networks while preserving their functions. My hypothesis is that an expansion and contraction in on | — | — | — | — | discard at quick |
| [00542](rounds/00542.md) | Codex | One-sided channel alignment after a screened classification repair. Ainsworth, Hayase and Srinivasa’s “Git Re-Basin: Merging Models modulo Permutation Symmetries” motivates matchin | +0.00 | — | — | — | discard at quick |
| [00541](rounds/00541.md) | Codex | Bergou, Gorbunov and Richtárik’s “Stochastic Three Points Method for Unconstrained Smooth Minimization” motivates comparing the current point with two opposite random perturbations | +0.00 | — | — | — | discard at quick |
| [00540](rounds/00540.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00539](rounds/00539.md) | Codex | Consumer rescaling after a screened classifier repair. Xiao et al.&#x27;s “SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models” motivates measuring | +0.00 | — | — | — | discard at quick |
| [00538](rounds/00538.md) | Codex | Projected POEM on a single screened token repair. Ivgi, Hinder and Carmon’s “DoG is SGD’s Best Friend: A Parameter-Free Dynamic Step Size Schedule” supplies the distance-over-gradi | +0.00 | — | — | — | discard at quick |
| [00537](rounds/00537.md) | Codex | Malladi et al.&#x27;s MeZO motivates seeded two-sided forward differences. My hypothesis is that useful repair directions occupy a small space of departures from checkpoint-internal reg | -2.32 | — | — | — | discard at quick |
| [00536](rounds/00536.md) | Codex | Sparse activation repair at a verified residual addition. Jordan et al.&#x27;s “REPAIR: REnormalizing Permuted Activations for Interpolation Repair” motivates restoring activation momen | +0.00 | — | — | — | discard at quick |
| [00535](rounds/00535.md) | Codex | Stich, Müller and Gärtner&#x27;s “Optimization of Convex Functions with Random Pursuit” motivates sampling a direction and approximately optimizing along its line. I adapt that operator | +0.00 | — | +0.00 | 11.46% | discard at full |
| [00534](rounds/00534.md) | Codex | I adapt Stich, Müller and Gärtner’s Random Pursuit to a sparse dictionary of plausible checkpoint repairs. The research hypothesis is that a few excessive contributions can conceal | — | — | — | — | discard at quick |
| [00533](rounds/00533.md) | Codex | Ainsworth, Hayase and Srinivasa&#x27;s “Git Re-Basin: Merging Models modulo Permutation Symmetries” motivates matching channel assignments. My hypothesis adapts matching to a single dam | +0.00 | — | — | — | discard at quick |
| [00532](rounds/00532.md) | Codex | Extend one measured stage, the incumbent&#x27;s Phase 1 paired repair screen. Kozak et al.&#x27;s “Zeroth-Order Optimization with Orthogonal Random Directions” motivates estimating direction | +0.00 | — | — | — | discard at quick |
| [00531](rounds/00531.md) | Codex | I adapt the cited orthogonal directional search to a basis estimated from the received checkpoint. My hypothesis is that a damaged projection can retain useful class information wh | — | — | — | — | discard at quick |
| [00530](rounds/00530.md) | Codex | Xiao et al.&#x27;s “SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models” motivates measuring input-channel activity jointly with consumer weight mag | +0.36 | -0.03 | — | — | discard at development |
| [00529](rounds/00529.md) | Codex | Extend one stage, the incumbent&#x27;s Phase 1 paired repair screen, with Stochastic Three Points. Bergou, Gorbunov and Richtárik&#x27;s “Stochastic Three Points Method for Unconstrained Smo | +0.00 | — | — | — | discard at quick |
| [00528](rounds/00528.md) | Codex | Use stochastic three points with a basis derived from the received network&#x27;s observable responses. Bergou, Gorbunov and Richtárik motivate comparing a center and two opposite pertu | — | — | — | — | discard at quick |
| [00527](rounds/00527.md) | Codex | Sparse activation repair through a measured convolutional consumer. Jordan et al.&#x27;s “REPAIR: REnormalizing Permuted Activations for Interpolation Repair” motivates restoring activa | — | — | — | — | discard at quick |
| [00526](rounds/00526.md) | Codex | Projected POEM on the incumbent&#x27;s sparse displacement. I use the two-point search and projection specified in the assignment&#x27;s arXiv 2502.05600 brief. The linked source for the ste | +0.00 | — | — | — | discard at quick |
| [00525](rounds/00525.md) | Codex | Seeded two-point block repair. Malladi et al.’s “Fine-Tuning Language Models with Just Forward Passes” motivates replaying seeded perturbations with opposite signs and estimating d | — | — | — | — | discard at quick |
| [00524](rounds/00524.md) | Codex | One-sided channel alignment. Ainsworth, Hayase and Srinivasa’s “Git Re-Basin: Merging Models modulo Permutation Symmetries” motivates matching channels by permutation. I adapt this | +0.00 | — | — | — | discard at quick |
| [00523](rounds/00523.md) | Codex | Stich, Müller and Gärtner’s “On the Convergence of Random Pursuit” motivates sampling a direction and optimizing along that line. I adapt it to one bounded, noisy line search throu | +0.00 | — | — | — | discard at quick |
| [00522](rounds/00522.md) | Codex | Activation-weighted sparse ablation of isolated incoming coefficients. Sun et al.&#x27;s “A Simple and Effective Pruning Approach for Large Language Models” motivates measuring a coeffi | +0.00 | — | — | — | discard at quick |
| [00521](rounds/00521.md) | Codex | Consumer rescaling after a screened first repair. Xiao et al.&#x27;s “SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models” explains how input-channe | — | — | — | — | discard at quick |
| [00520](rounds/00520.md) | Codex | Extend the first screened classifier repair with orthogonal zeroth-order search. Kozak et al., “Zeroth-order optimization with orthogonal random directions,” motivate estimating di | +0.00 | — | — | — | discard at quick |
| [00519](rounds/00519.md) | Codex | Low-rank residual correction at observed affine-to-BatchNorm interfaces. The source is “SVD-LLM: Truncation-aware Singular Value Decomposition for Large Language Model Compression. | +0.00 | — | — | — | discard at quick |
| [00518](rounds/00518.md) | Codex | Sparse activation repair through a projection bias. Jordan et al.&#x27;s “REPAIR: REnormalizing Permuted Activations for Interpolation Repair” motivates restoring activation moments whe | +0.00 | — | — | — | discard at quick |
| [00517](rounds/00517.md) | Codex | Extend the incumbent&#x27;s scored spatial convolution repair with Stochastic Three Points. Bergou, Gorbunov and Richtárik&#x27;s “Stochastic Three Points Method for Unconstrained Smooth Min | — | — | — | — | discard at quick |
| [00516](rounds/00516.md) | Codex | Sparse edit consensus for hidden normalization parameters. Yadav et al.&#x27;s paper “TIES-Merging: Resolving Interference When Merging Models” motivates trimming small displacements, r | — | — | — | — | discard at quick |
| [00515](rounds/00515.md) | Codex | One-sided channel alignment. Ainsworth, Hayase and Srinivasa&#x27;s “Git Re-Basin: Merging Models modulo Permutation Symmetries” motivates matching hidden coordinates by their activatio | +0.00 | — | — | — | discard at quick |
| [00514](rounds/00514.md) | Codex | Extend one screened classifier repair with Projected POEM, as specified in the assignment’s arXiv 2502.05600 brief. The primary source for the step rule is Ivgi, Hinder and Carmon’ | +0.00 | -0.10 | — | — | discard at development |
| [00513](rounds/00513.md) | Codex | Test a sparse correction for a persistent token-class prior error. Berthelot et al., “ReMixMatch: Semi-Supervised Learning with Distribution Alignment and Augmentation Anchoring,” | +0.00 | — | — | 11.45% | discard at full |
| [00512](rounds/00512.md) | Codex | Complete a partially applied affine change, then compress the completed change back into the incumbent&#x27;s edit budget. Sun et al.&#x27;s “A Simple and Effective Pruning Approach for Larg | +0.00 | +0.00 | — | — | discard at development |
| [00511](rounds/00511.md) | Codex | Extend the incumbent&#x27;s classifier repair with one alternative readout built from class directions in a regularized within-class covariance metric. Chen, Wiesel, Eldar and Hero&#x27;s pa | +0.00 | — | — | — | discard at quick |
| [00510](rounds/00510.md) | Codex | Repair a broken correspondence between feed-forward keys and values by exchanging columns of the contraction matrix. Geva et al.&#x27;s paper “Transformer Feed-Forward Layers Are Key-Va | +0.00 | +0.00 | — | — | discard at development |
| [00509](rounds/00509.md) | Codex | Replicated partial whitening of the incumbent&#x27;s normalization output. Su et al.&#x27;s paper “Whitening Sentence Representations for Better Semantics and Faster Retrieval” motivates rem | +0.00 | — | — | — | discard at quick |
| [00508](rounds/00508.md) | Codex | Extend R443&#x27;s diversity stage with a discrete change to the features entering a spatial readout. Shang et al.&#x27;s paper “Understanding and Improving Convolutional Neural Networks via | +0.00 | — | — | — | discard at quick |
| [00507](rounds/00507.md) | Codex | Spatially averaged associative-memory editing of a reconstruction convolution. Meng et al.&#x27;s paper “Mass-Editing Memory in a Transformer” derives a simultaneous key-value correctio | +0.00 | — | — | — | discard at quick |
| [00506](rounds/00506.md) | Codex | Residual class-mass repair. Berthelot et al.&#x27;s “ReMixMatch: Semi-Supervised Learning with Distribution Alignment and Augmentation Anchoring” motivates matching the marginal distrib | +0.00 | — | — | — | discard at quick |
| [00505](rounds/00505.md) | Codex | Extend R443&#x27;s diversity stage with a signed inverse gain at a BatchNorm input. Schneider et al.&#x27;s paper “Improving robustness against common corruptions by covariate shift adaptati | +0.00 | +0.00 | — | — | discard at development |
| [00504](rounds/00504.md) | Codex | Ordinal slices for a damaged scalar spatial readout. Li&#x27;s paper “Sliced Inverse Regression for Dimension Reduction” motivates estimating a feature direction from differences betwee | +0.00 | — | — | — | discard at quick |
| [00503](rounds/00503.md) | Codex | Apply a second, covariance-based correction to the screened classifier repair. Jerome H. Friedman&#x27;s paper “Regularized Discriminant Analysis” motivates shrinking within-class covar | +0.00 | — | — | — | discard at quick |
| [00502](rounds/00502.md) | Codex | Isolate Neon R488&#x27;s out_var refinement in R443&#x27;s diversity stage. Mishkin and Matas&#x27;s paper “All you need is a good init” uses measured activation variance to rescale weights. I ad | +0.05 | +0.03 | +0.00 | 11.47% | discard at full |
| [00501](rounds/00501.md) | Codex | Estimate a short temporal correction from the cross-spectrum of a reconstructed waveform and its development reference. Welch&#x27;s paper “The Use of Fast Fourier Transform for the Est | +0.00 | — | — | — | discard at quick |
| [00500](rounds/00500.md) | Codex | Fold a missing feature into an untouched producer while retaining the entire first repair. Ding et al., in “RepVGG: Making VGG-style ConvNets Great Again,” show how a pointwise bra | +0.00 | — | — | — | discard at quick |
| [00499](rounds/00499.md) | Codex | Extend only R415&#x27;s diversity candidate generation through R443&#x27;s _plan hook. Wang et al.&#x27;s “ATOMO: Communication-efficient Learning via Atomic Sparsification” derives magnitude-pro | +0.00 | +0.00 | — | — | discard at development |
| [00498](rounds/00498.md) | Codex | Infer a sparse error in the mean of a hidden rectified channel from the running statistics of the next BatchNorm. Nagel et al., “Data-Free Quantization Through Weight Equalization | +0.00 | — | — | — | discard at quick |
| [00497](rounds/00497.md) | Codex | Recover the missing action of a partially successful matrix repair using measured input correlations. He, Zhang and Sun’s “Channel Pruning for Accelerating Very Deep Neural Network | +0.00 | — | — | — | discard at quick |
| [00496](rounds/00496.md) | Codex | Extend only R415&#x27;s diversity candidate generation through R443&#x27;s _plan hook. Luo, Wu and Lin&#x27;s paper “ThiNet: A Filter Level Pruning Method for Deep Neural Network Compression” mot | +0.00 | — | — | — | discard at quick |
| [00495](rounds/00495.md) | Codex | Test signed coordinate gain errors inside attention. Du, Hu and Lee’s “Algorithmic Regularization in Learning Deep Homogeneous Models: Layers are Automatically Balanced” motivates | +0.00 | — | — | — | discard at quick |
| [00494](rounds/00494.md) | Codex | Exposure-weighted completion of a screened repair. Sun et al., “A Simple and Effective Pruning Approach for Large Language Models” (Wanda), rank weights by magnitude times input ac | +0.00 | — | — | — | discard at quick |
| [00493](rounds/00493.md) | Codex | Extend exactly R415&#x27;s diversity candidate generation through R443&#x27;s _plan hook. Frantar and Alistarh&#x27;s paper “SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Sho | +0.00 | +0.00 | — | — | discard at development |
| [00492](rounds/00492.md) | Codex | LayerNorm-aware sparse gain completion. Ba, Kiros and Hinton’s “Layer Normalization” gives the centering identity used here. A constant added across the coordinates entering LayerN | +0.00 | — | — | — | discard at quick |
| [00491](rounds/00491.md) | Codex | Add a sparse residual path through the convolution immediately feeding a successful spatial readout repair. Mallat and Zhang’s “Matching Pursuits with Time-Frequency Dictionaries” | +0.00 | — | — | — | discard at quick |
| [00490](rounds/00490.md) | Codex | Extend exactly one stage, R415&#x27;s diversity candidate generation, with a paired test of the support size of an already screened repair. The observed incumbent uses floor(0.9 × 68139 | +0.00 | — | — | — | discard at quick |
| [00489](rounds/00489.md) | Codex | Recover a signed exchange of shared embedding coordinates. Radford et al., “Learning Transferable Visual Models From Natural Language Supervision,” use two normalized linear projec | +0.00 | — | — | 11.45% | discard at full |
| [00488](rounds/00488.md) | Codex | Owen and Perry’s “Bi-cross-validation of the SVD and the nonnegative matrix factorization” predicts a held-out matrix block using the other three blocks. I adapt that construction | +0.00 | — | — | — | discard at quick |
| [00487](rounds/00487.md) | Codex | Extend only R415&#x27;s diversity candidate generator with a finite search over opposite hidden-channel responses. Shang et al., “Understanding and Improving Convolutional Neural Networ | +0.00 | — | — | — | discard at quick |
| [00486](rounds/00486.md) | Codex | Transfer a replicated spatial readout gain through a nonlinear activation. Ramachandran, Zoph and Le&#x27;s “Searching for Activation Functions” introduces Swish, x·sigmoid(βx). This su | +0.00 | — | — | — | discard at quick |
| [00485](rounds/00485.md) | Codex | Complete a partially successful repair by matching the remaining weight moments while holding every first-stage edit fixed. Huang and Belongie’s “Arbitrary Style Transfer in Real-t | +0.00 | — | — | — | discard at quick |
| [00484](rounds/00484.md) | Codex | Extend R415&#x27;s diversity screen with one correction confined to the strong incumbent&#x27;s existing edit support. Salimans and Kingma&#x27;s paper “Weight Normalization: A Simple Reparameter | +0.00 | +0.00 | — | — | discard at development |
| [00483](rounds/00483.md) | Codex | Recover a signed gain error in one branch of a multiscale decoder. Xie et al., “SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers,” describe projec | +0.00 | +0.00 | — | — | discard at development |
| [00482](rounds/00482.md) | Codex | Use matching pursuit on measured hidden-channel responses after the first dense repair. Mallat and Zhang’s paper “Matching Pursuits with Time-Frequency Dictionaries” motivates choo | +0.00 | — | — | — | discard at quick |
| [00481](rounds/00481.md) | Codex | Extend R415&#x27;s diversity candidate generation with one continuation of a successful, budget-limited magnitude repair. David Donoho&#x27;s paper “De-noising by Soft-Thresholding” supplies | +0.00 | — | — | — | discard at quick |
| [00480](rounds/00480.md) | Codex | Recover disrupted frequency order in an expanding convolutional filter bank. Atkins, Boman and Hendrickson’s paper “A Spectral Algorithm for Seriation and the Consecutive Ones Prob | +0.00 | — | — | — | discard at quick |
| [00479](rounds/00479.md) | Codex | Test a sparse correction to the residual channel means of the first repair. Nagel et al., “Data-Free Quantization Through Weight Equalization and Bias Correction,” motivates compen | +0.00 | +0.00 | — | — | discard at development |
| [00478](rounds/00478.md) | Codex | Extend only the incumbent’s spatial readout repair. Hoerl and Kennard’s paper “Ridge Regression: Biased Estimation for Nonorthogonal Problems” motivates regularizing the residual p | +0.00 | — | — | — | discard at quick |
| [00477](rounds/00477.md) | Codex | Recover a localized change of channel basis between consecutive hidden affine maps. Peter H. Schönemann’s paper “A generalized solution of the orthogonal Procrustes problem” suppli | +0.00 | — | — | — | discard at quick |
| [00476](rounds/00476.md) | Codex | Conditional replay of a complementary sparse repair. Yadav et al., “TIES-Merging: Resolving Interference When Merging Models,” motivates separating compatible parameter changes bef | +0.00 | +0.12 | +0.00 | 11.56% | discard at full |
| [00475](rounds/00475.md) | Codex | Extend exactly one search stage, R415&#x27;s diversity candidate generation, with a continuation of the already successful sparse incumbent. Salimans and Kingma&#x27;s paper “Weight Normaliz | +0.00 | — | — | — | discard at quick |
| [00474](rounds/00474.md) | Codex | Test for a shared additive error across a small group of hidden projection channels. Owen and Perry’s “Bi-cross-validation of the SVD and the nonnegative matrix factorization” moti | +0.00 | — | — | — | discard at quick |
| [00473](rounds/00473.md) | Codex | Conditional consumer variance correction. Sun et al., “A Simple and Effective Pruning Approach for Large Language Models,” motivates measuring the importance of a weight through it | +0.00 | — | — | — | discard at quick |
| [00472](rounds/00472.md) | Codex | Extend only R443&#x27;s replicated hidden-affine centroid reflection. Kevin Meng et al., “Locating and Editing Factual Associations in GPT,” motivates a constrained rank-one edit that m | +0.00 | +0.00 | — | — | discard at development |
| [00471](rounds/00471.md) | Codex | Repair an excessive query-independent attention preference. Yin et al., “Disentangled Non-Local Neural Networks”, decompose attention into pairwise and unary terms. Their decomposi | +0.00 | — | — | — | discard at quick |
| [00470](rounds/00470.md) | Codex | Conditional hidden-layer mean correction. Nagel et al., “Data-Free Quantization Through Weight Equalization and Bias Correction,” motivates compensating systematic changes in affin | +0.00 | — | — | — | discard at quick |
| [00469](rounds/00469.md) | Codex | Extend R415’s existing diversity candidate generation with one signed Q/K permutation. Ainsworth, Hayase and Srinivasa’s “Git Re-Basin: Merging Models modulo Permutation Symmetries | +0.00 | +0.00 | — | — | discard at development |
| [00468](rounds/00468.md) | Codex | Repair isolated multiplicative errors in dot-product attention by attenuating selected key-weight rows. Vaswani et al., “Attention Is All You Need”, Section 3.2.1, motivates contro | +0.00 | — | — | — | discard at quick |
| [00467](rounds/00467.md) | Codex | Conditional signed channel cycles. Section 5.1 of “BenchTheWeights” motivates retaining a useful first edit while investigating complementary damage. The proposed estimator is new. | +0.00 | — | — | — | discard at quick |
| [00466](rounds/00466.md) | Codex | Extend only R81&#x27;s residual weight-symmetry stage with a signed Q/K permutation restricted to supported cycles. Singh and Jaggi&#x27;s “Model Fusion via Optimal Transport” motivates deri | +0.00 | — | — | — | discard at quick |
| [00465](rounds/00465.md) | Codex | Spatial Wiener repair for an anomalously noisy convolution. Lebrun, Buades and Morel’s paper “Implementation of the ‘Non-Local Bayes’ (NL-Bayes) Image Denoising Algorithm” motivate | +0.00 | — | — | 11.45% | discard at full |
| [00464](rounds/00464.md) | Codex | Fit a complementary orthogonal correction to two untouched input channels of a hidden consumer after a successful first repair. Figure 13 of “BenchTheWeights” motivates looking dow | +0.00 | — | — | — | discard at quick |
| [00463](rounds/00463.md) | Codex | Extend the incumbent&#x27;s residual weight-symmetry stage with the smaller R457 activation-ranked Q/K repair. Singh and Jaggi&#x27;s “Model Fusion via Optimal Transport” motivates matching | +0.00 | +0.05 | — | — | discard at development |
| [00462](rounds/00462.md) | Codex | Recover a shared gain error at one spatial position of a hidden convolution. Ding et al.&#x27;s “RepVGG: Making VGG-style ConvNets Great Again” shows how a pointwise branch can be embed | +0.00 | — | — | — | discard at quick |
| [00461](rounds/00461.md) | Codex | Mean-preserving repair of a residual hidden-channel gain error. The supplied trace from “BenchTheWeights”, section 5.3, motivates spending a scarce remaining screen on a complement | +0.00 | — | — | — | discard at quick |
| [00460](rounds/00460.md) | Codex | Extend only Round 00443&#x27;s centroid-reflection stage with one variance-regularized estimate of reflection strength. Its existing comparison between strengths 1 and 2 implies a conti | +0.00 | +0.00 | — | — | discard at development |
| [00459](rounds/00459.md) | Codex | Repair isolated impulses in spectrally concentrated temporal weights. Knapp and Carter’s “The generalized correlation method for estimation of time delay” supplies the phase transf | +0.00 | — | — | — | discard at quick |
| [00458](rounds/00458.md) | Codex | Conditional hidden-channel exchange after a successful first repair. The paper “BenchTheWeights”, section 5.1, motivates retaining intermediate repairs for joint trials. My propose | +0.00 | — | — | — | discard at quick |
| [00457](rounds/00457.md) | Codex | Extend only the incumbent&#x27;s residual weight-symmetry stage with R182&#x27;s activation-ranked Q/K assignment union. Singh and Jaggi&#x27;s “Model Fusion via Optimal Transport” motivates matc | +0.00 | +0.03 | — | 11.45% | discard at full |
| [00456](rounds/00456.md) | Codex | Spatial tap exchange. Cohen and Welling’s “Group Equivariant Convolutional Networks” supplies the eight rotations and reflections of the square. My hypothesis is that a learned ima | +0.00 | — | — | — | discard at quick |
| [00455](rounds/00455.md) | Codex | Consumer-side variance equalization. Figure 13 of “BenchTheWeights” motivates moving from an abnormal intermediate signal to the downstream operation that actually transmits it. Th | +0.00 | +0.04 | — | 11.42% | discard at full |
| [00454](rounds/00454.md) | Codex | Extend only Round 00443&#x27;s replicated centroid-reflection planner. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models establishes the equivalen | +0.00 | — | — | — | discard at quick |
| [00453](rounds/00453.md) | Codex | Repair a shared, input-dependent displacement of hidden feed-forward gates. Noam Shazeer&#x27;s “GLU Variants Improve Transformer” describes the nonlinear and multiplicative operations | +0.00 | — | — | — | discard at quick |
| [00452](rounds/00452.md) | Codex | Replicated hidden-filter subtraction. Section 5.3 of “BenchTheWeights” motivates reserving part of the search budget for a different repair family after progress stalls. The propos | +0.00 | — | — | — | discard at quick |
| [00451](rounds/00451.md) | Codex | Extend only Round 00443&#x27;s centroid-reflection proposal stage with a localized, power-preserving output-row correction. The incumbent requires the sum of its per-output advantages t | +0.00 | +0.00 | — | — | discard at development |
| [00450](rounds/00450.md) | Codex | Compensate excess attention gain through sparse key-projection edits. Vaswani et al., “Attention Is All You Need,” §3.2.1–3.2.2, defines attention through scaled query–key dot prod | +0.00 | — | — | — | discard at quick |
| [00449](rounds/00449.md) | Codex | Conditional signed channel exchange. Section 5.1 of “BenchTheWeights” motivates retaining a structurally supported first repair despite a flat score. The proposed tensor mechanism | +0.00 | — | — | — | discard at quick |
| [00448](rounds/00448.md) | Codex | Extend only Round 00443&#x27;s centroid-reflection proposal stage with a sign-preserving column gain correction. Xiao et al.&#x27;s “SmoothQuant: Accurate and Efficient Post-Training Quantiz | +0.00 | — | — | — | discard at quick |
| [00447](rounds/00447.md) | Codex | Paired projection coordinate exchange. Radford et al., “Learning Transferable Visual Models From Natural Language Supervision,” Figure 3, shows how separately projected image and t | +0.00 | — | — | — | discard at quick |
| [00446](rounds/00446.md) | Codex | Consumer contrast exchange. Figure 13 of “BenchTheWeights” motivates testing the receiving layer when evidence for changing an upstream producer is weak. I propose an input-channel | +0.00 | — | — | — | discard at quick |
| [00445](rounds/00445.md) | Codex | Extend only Round 00443&#x27;s centroid-reflection proposal stage with a mean-matched alternative. Nagel et al.&#x27;s “Data-Free Quantization Through Weight Equalization and Bias Correction | +0.00 | -0.01 | — | — | discard at development |
| [00444](rounds/00444.md) | Codex | Ho, Jain and Abbeel&#x27;s “Denoising Diffusion Probabilistic Models” motivates using the simplified noise-prediction loss in Eq. 14 to test spatial repairs against development targets. | +0.00 | — | — | — | discard at quick |
| [00443](rounds/00443.md) | Codex | Replicated centroid reflection. The supplied trajectory analysis in §5.3 of “BenchTheWeights” motivates reserving screens for a different repair family when the incumbent stalls. T | +0.00 | +0.06 | — | 11.45% | keep at full |
| [00442](rounds/00442.md) | Codex | Extend Round 00415&#x27;s D2 spectral candidate generation with sparse completion of interrupted low-rank structure. Owen and Perry&#x27;s “Bi-cross-validation of the SVD and the nonnegative | +0.00 | — | — | — | discard at quick |
| [00441](rounds/00441.md) | Codex | Depth Anything V2 uses relative-depth comparisons in its DA-2K evaluation. That motivates testing spatial ordering as evidence for a misplaced decoder coefficient. The proposed rep | +0.00 | — | — | 11.00% | discard at full |
| [00440](rounds/00440.md) | Codex | Round 00440 tests coupled channel-length and correlation repair. The supplied §5.1 trace from “BenchTheWeights” motivates retaining a provisional edit across a flat paired comparis | -0.20 | — | — | — | discard at quick |
| [00439](rounds/00439.md) | Codex | Extend only D2 spectral deflation in Round 00415&#x27;s _generate_diverse_candidates. The parent requires peer matrices and enough room for a whole-matrix edit. I propose estimating an | +0.15 | +0.05 | — | — | discard at development |
| [00438](rounds/00438.md) | Codex | Fold a short, measured waveform correction into the final synthesis convolution. Défossez et al., “High Fidelity Neural Audio Compression”, motivates the choice of a temporal decod | +0.00 | — | — | — | discard at quick |
| [00437](rounds/00437.md) | Codex | The supplied Figure 13 trajectory from “BenchTheWeights” motivates moving from an unsuccessful producer hypothesis to the consuming block. I propose a sparse correction of individu | +0.00 | +0.00 | — | — | discard at development |
| [00436](rounds/00436.md) | Codex | Extend only the D2 spectral repair inside Round 00415’s _generate_diverse_candidates. Its existing deflation requires peer tensors and enough budget for the whole matrix. A coheren | +0.00 | — | — | — | discard at quick |
| [00435](rounds/00435.md) | — | Budgeted proposal diversity after first-family stall (budgeted_proposal_diversity). Informed by the supplied BenchTheWeights evaluation preprint excerpt for Section 5.3 (https://ar | — | — | — | 11.00% | keep at full |
| [00434](rounds/00434.md) | Codex | Replicated fan-in gain inversion for convolutional classifiers. He, Zhang and Sun’s “Channel Pruning for Accelerating Very Deep Neural Networks” decomposes a convolution into input | +0.00 | — | — | — | discard at quick |
| [00433](rounds/00433.md) | Codex | Round 00433 reserves three paired screens for signed common-component removal after the incumbent search stalls. The supplied BenchTheWeights trajectory analysis (§5.3, identified | +0.00 | +0.56 | — | 10.58% | discard at full |
| [00432](rounds/00432.md) | Codex | Extend only Round 00420&#x27;s static axis-anomaly stage with a sparse inverse for attenuated weight channels. In the supplied implementation, individual channel RMS tests look upward, | +0.00 | — | — | — | discard at quick |
| [00431](rounds/00431.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00430](rounds/00430.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00429](rounds/00429.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00428](rounds/00428.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00427](rounds/00427.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00426](rounds/00426.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00425](rounds/00425.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00424](rounds/00424.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00423](rounds/00423.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00422](rounds/00422.md) | Neon | Compact independent-mechanism specialist (_btw_feature_00422.py, ~34 KB UTF-8, well under the 120,000-byte cap, replacing the oversized 171,412-byte draft without duplicating any f | +0.00 | — | — | — | discard at quick |
| [00421](rounds/00421.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00420](rounds/00420.md) | Neon | Wave 68 slot 1 incumbent-extension wrapping and extending exactly one measured parent repair stage: adaptive.structural_priors in the frozen Round 00081 SymPS-ZO implementation (ro | +0.00 | +0.02 | — | 10.58% | keep at full |
| [00419](rounds/00419.md) | Neon | Multi-scale pyramid BatchNorm running-moment inverse and hierarchical stage-interface repair (_btw_feature_00419.py, ~36 KB UTF-8, replacing the oversized 153,376-byte draft withou | +0.00 | — | — | — | discard at quick |
| [00418](rounds/00418.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00417](rounds/00417.md) | Neon | Compact incumbent-extension (~36 KB, replacing the oversized 137,209-byte copy by importing the immutable R81 parent modules instead of duplicating them) that wraps and extends exa | +0.00 | +0.00 | — | — | discard at development |
| [00416](rounds/00416.md) | Neon | Gauge-invariant head-space multi-head attention (MHA) repair for speech and audio transformers (e.g., Whisper), executed inside R81&#x27;s shared episode via fallback.shared_episode(pro | +0.00 | — | — | — | discard at quick |
| [00415](rounds/00415.md) | Neon | Budgeted proposal diversity after first-family stall (budgeted_proposal_diversity). Informed by the supplied BenchTheWeights evaluation preprint excerpt for Section 5.3 (https://ar | +0.02 | +0.27 | — | — | discard at development |
| [00414](rounds/00414.md) | Neon | Direct incumbent-extension of the frozen Round 00081 implementation (round_00081_symps_zo.py, pinned at primary_source, and its immutable companion adaptive.py). No external arXiv | -0.84 | — | — | 10.51% | discard at full |
| [00413](rounds/00413.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00412](rounds/00412.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00411](rounds/00411.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00410](rounds/00410.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00409](rounds/00409.md) | Neon | Compact consumer-localization and next-block refinement specialist integrated cleanly into frozen R81 (round_00081_symps_zo.py), replacing the oversized 132,766-byte prior draft wi | +0.00 | — | — | — | discard at quick |
| [00408](rounds/00408.md) | Neon | Incumbent-extension of exactly one measured parent repair stage: Frozen Round 00081 Stage 2 (symps_low_dof_refine in round_00081_symps_zo.py, pinned in primary_source).  Diagnosis | +0.00 | +0.00 | — | — | discard at development |
| [00407](rounds/00407.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00406](rounds/00406.md) | Neon | Budgeted Post-Stall Proposal Diversity extending Frozen R81 (round_00081_symps_zo.py), grounded in the BenchTheWeights paper (&quot;BenchTheWeights&quot;, Section 5.3, https://arxiv.org/html | -0.04 | — | — | — | discard at quick |
| [00405](rounds/00405.md) | Neon | Incumbent-extension of exactly one measured parent repair stage: frozen Round 00081 Stage 2 (symps_low_dof_refine in round_00081_symps_zo.py, pinned in primary_source). The extensi | +0.00 | +0.06 | — | — | discard at development |
| [00404](rounds/00404.md) | Neon | Dual-Encoder Cross-Modal Affinity &amp; Residual-Stream Repair (_btw_feature_00404.py), grounded in Kan Wu, Houwen Peng, Zhenghong Zhou, Bin Xiao, Mengchen Liu, Lu Yuan, Hong Xuan, Mic | +0.00 | — | — | — | discard at quick |
| [00403](rounds/00403.md) | Neon | Staged Internal-Invariant Coupled Repair (_btw_feature_00403.py), directly grounded in the BenchTheWeights paper (&quot;BenchTheWeights&quot;, Section 5.1, https://arxiv.org/html/2611.37936v | +0.00 | — | — | — | discard at quick |
| [00402](rounds/00402.md) | Neon | Incumbent-extension of exactly one measured parent repair stage: frozen Round 00081 Stage 2 (symps_low_dof_refine in round_00081_symps_zo.py, pinned in primary_source), complemente | +0.00 | -0.05 | — | — | discard at development |
| [00401](rounds/00401.md) | Neon | Diffusion U-Net Signal-Flow &amp; Conditioning Repair (ddpm_unet_flow_repair), grounded in Jonathan Ho, Ajay Jain, and Pieter Abbeel (NeurIPS 2020), &quot;Denoising Diffusion Probabilistic | +0.00 | — | — | — | discard at quick |
| [00400](rounds/00400.md) | Neon | Consumer-First Signal Localization with Next-Block Independent Verification (_btw_feature_00400.py), packaged as a read-only fallback.shared_episode(probe) specialist over exact fr | +0.00 | — | — | — | discard at quick |
| [00399](rounds/00399.md) | Neon | Incumbent-extension of exactly one measured parent repair stage: frozen Round 00081 Stage 0a structural_priors (adaptive.py, invoked in round_00081_symps_zo.py, pinned in primary_s | +0.00 | -0.07 | — | — | discard at development |
| [00398](rounds/00398.md) | Neon | Spectral Correlation-Trap &amp; Causal Signal-Propagation Repair (SCPR) for the dense prediction domain (segmentation, depth, and spatial dense map prediction), grounded in Charles H. | +0.00 | — | — | — | discard at quick |
| [00397](rounds/00397.md) | Neon | Budgeted Post-Stall Local Diverse Repair (budgeted_local_diverse) for single-head image classifiers, directly motivated by the BenchTheWeights Section 5.3 trajectory analysis (&quot;Ben | +0.00 | -0.03 | — | — | discard at development |
| [00396](rounds/00396.md) | Neon | Structured Sub-Tensor Residual Extension of Frozen R81 Stage 2 (symps_low_dof_refine in round_00081_symps_zo.py, pinned in primary_source).  1. Grounding in Frozen R81 and Literatu | +0.00 | — | — | — | discard at quick |
| [00395](rounds/00395.md) | Neon | Causal First-Onset Channel Equalization &amp; Bias Correction (CEBC) for the Speech and Audio domain, grounded in Markus Nagel, Mart van Baalen, Tijmen Blankevoort, and Max Welling (IC | +0.00 | +0.00 | — | — | discard at development |
| [00394](rounds/00394.md) | Neon | Staged Joint Repair via Internal Structural Invariants (SJIR), directly informed by the BenchTheWeights Section 5.1 and Table 5 trace analysis (https://arxiv.org/html/2611.37936v1# | -1.04 | — | — | — | discard at quick |
| [00393](rounds/00393.md) | Neon | Incumbent-extension of exactly one measured parent repair stage — Stage 0 of frozen Round 00081 (run_round_00081 in round_00081_symps_zo.py, pinned at primary_source, together with | — | — | — | — | error at runner |
| [00392](rounds/00392.md) | Neon | Probe-Guided Representation Trajectory &amp; Exact Counterfactual Intervention (PRTI) for image classification, grounded in Guillaume Alain and Yoshua Bengio (ICLR 2017 Workshop), &quot;Und | +0.00 | — | — | — | error at runner |
| [00391](rounds/00391.md) | Neon | Grounded in &quot;BenchTheWeights&quot; (Section 5, Figure 13, https://arxiv.org/html/2611.37936v1#S5.F13) — specifically the GPT-6.2 Astra consumer-localization trajectory where paired chec | — | — | — | — | error at runner |
| [00390](rounds/00390.md) | Neon | Incumbent-extension of exactly one measured parent repair stage — Stage 0 of frozen Round 00081 (run_round_00081 in round_00081_symps_zo.py, pinned at primary_source, together with | +0.00 | -0.11 | — | — | discard at development |
| [00389](rounds/00389.md) | Neon | Residual-Stream Sublayer Moment Conservation &amp; Surgical Component Repair (RS-SMCR) for language transformers, implemented as a compact (~34 KB, replacing the rejected 137,185-byte | +0.00 | — | — | — | discard at quick |
| [00388](rounds/00388.md) | Neon | Budgeted Dual-Family Local Repair after Stall, grounded in &quot;BenchTheWeights&quot; Section 5.3 (&quot;budgeted-proposal-diversity&quot;, https://arxiv.org/html/2611.37936v1#S5.SS3) and extending f | +0.00 | — | — | — | discard at quick |
| [00387](rounds/00387.md) | Neon | Incumbent-extension of exactly one measured frozen Round 00081 repair stage -- Stage 2 (symps_low_dof_refine in round_00081_symps_zo.py, pinned at primary_source, building on low-D | +0.00 | +0.00 | — | — | discard at development |
| [00386](rounds/00386.md) | Neon | Peer-Manifold Spectral &amp; Affine Signal-Conservation Repair with Exact Readout Verification for scientific neural networks (protein/DNA/molecule transformers such as ESM-2/ChemBERTa | +0.01 | -0.07 | — | — | discard at development |
| [00385](rounds/00385.md) | Neon | Staged-Joint-Repair with Internal Structural Invariant Retention, grounded in &quot;BenchTheWeights&quot; Section 5.1 and Table 5 (https://arxiv.org/html/2611.37936v1#S5.SS1) and built as a | +0.00 | — | — | — | discard at quick |
| [00384](rounds/00384.md) | Neon | Incumbent-extension of exactly one measured frozen R81 repair stage — Stage 2 (symps_low_dof_refine in frozen Round 00081, round_00081_symps_zo.py, pinned at primary_source) — pres | -0.13 | — | — | — | discard at quick |
| [00383](rounds/00383.md) | Neon | Cross-Modal Cone Geometry, Pre-Projection Affine Pullback, and Dual-Tower Signal-Conservation Repair for Vision-and-Language models (e.g., CLIP, OpenCLIP, SigLIP, BLIP, ViLT, TrOCR | +0.00 | — | — | — | discard at quick |
| [00382](rounds/00382.md) | Neon | Consumer-First Intermediate Signal Localization with Independent Next-Block Witness, grounded in the BenchTheWeights trajectory study (&quot;BenchTheWeights&quot;, Section 5, Figure 13, http | +0.00 | — | — | — | discard at quick |
| [00381](rounds/00381.md) | Neon | Incumbent-extension of exactly one measured frozen R81 repair stage — Stage 2 (symps_low_dof_refine in frozen Round 00081, round_00081_symps_zo.py, pinned at the primary_source URL | +0.00 | +0.00 | — | — | discard at development |
| [00380](rounds/00380.md) | Neon | Unnormalized Conv2d Signal-Propagation Conservation (SPP) Repair for the image generation domain (exemplified by TAESD, Ollin Boer Bohan&#x27;s norm-free Tiny AutoEncoder for Stable Dif | +0.00 | +0.00 | — | — | discard at development |
| [00379](rounds/00379.md) | Neon | Budgeted post-stall proposal diversity directly grounded in the BenchTheWeights trajectory analysis (Section 5.3 &amp; Figure 7, https://arxiv.org/html/2611.37936v1#S5.SS3) and inspect | +0.00 | — | — | — | discard at quick |
| [00378](rounds/00378.md) | Neon | Directly extends exactly one measured parent repair stage of frozen Round 00081—adaptive.moments in adaptive.py (invoked first in run_round_00081 in round_00081_symps_zo.py, pinned | — | — | — | — | error at runner |
| [00377](rounds/00377.md) | Neon | Dense Multi-Scale Signal-Flow Conservation &amp; Pre-Rectification Head Repair for BatchNorm-free ViT-pyramid dense predictors, grounded in Yang et al. (NeurIPS 2024), &quot;Depth Anything | +0.00 | — | — | — | discard at quick |
| [00376](rounds/00376.md) | Neon | Staged Internal-Invariant Provisional Keep &amp; Coupled Joint Repair (_btw_feature_00376.py), directly informed by BenchTheWeights Section 5.1 / Table 5 (https://arxiv.org/html/2611.3 | — | — | — | — | error at runner |
| [00375](rounds/00375.md) | Neon | Directly extends exactly one measured parent repair stage of frozen Round 00081 — adaptive.branch_gates in adaptive.py (invoked by run_round_00081 in round_00081_symps_zo.py, pinne | +0.00 | — | — | — | discard at quick |
| [00374](rounds/00374.md) | Neon | Weight-Norm-Aware Audio Codec Signal-Flow Diagnosis &amp; Closed-Form Reconstruction Repair, grounded in Défossez et al. (2022), &quot;High Fidelity Neural Audio Compression&quot; (TMLR 2023, ht | +0.00 | — | — | — | discard at quick |
| [00373](rounds/00373.md) | Neon | Consumer-Localized Producer/Stage Repair inside frozen Round 00081&#x27;s shared episode (fallback.shared_episode(probe)), directly informed by the BenchTheWeights paper&#x27;s individual-tr | +0.00 | — | — | — | discard at quick |
| [00372](rounds/00372.md) | Neon | Directly extends one measured parent repair stage of frozen Round 00081 — Stage 2 symps_low_dof_refine in round_00081_symps_zo.py (pinned in primary_source) — into **Activation-Ver | +0.00 | -0.05 | — | — | discard at development |
| [00371](rounds/00371.md) | Neon | Replication-verified Heavy-Tailed Spectral Outlier Subspace Repair for image classification (Linear and non-grouped Conv2d internal operators), informed by Martin &amp; Mahoney (JMLR 2 | +0.00 | — | — | — | discard at quick |
| [00370](rounds/00370.md) | Neon | Grounded in BenchTheWeights Section 5.3 (&quot;Budgeted Proposal Diversity&quot;, https://arxiv.org/html/2611.37936v1#S5.SS3), whose trace analysis showed that failed recovery trajectories f | -1.90 | — | — | — | discard at quick |
| [00369](rounds/00369.md) | Neon | Directly extends one measured parent repair stage of frozen Round 00081 — adaptive.structural_priors(ep) (invoked inside run_round_00081 in round_00081_symps_zo.py, pinned in prima | +0.00 | -0.07 | — | — | discard at development |
| [00368](rounds/00368.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00367](rounds/00367.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00366](rounds/00366.md) | Neon | Directly extends one measured parent repair stage of frozen Round 00081 (round_00081_symps_zo.py, which invokes adaptive.branch_gates(ep) in run_round_00081), informed by the froze | +0.00 | -0.10 | — | — | discard at development |
| [00365](rounds/00365.md) | Neon | Exact Multi-Layer QK-OV Self-Attention Circuit Repair via Verified Nonlinear Encoder Replay, informed by Elhage et al. (2021), &quot;A Mathematical Framework for Transformer Circuits&quot; ( | +0.00 | — | — | — | discard at quick |
| [00364](rounds/00364.md) | Neon | Consumer-localized sparse repair with next-block refinement, informed by the Section 5 Figure 13 individual trace of GPT-6.2 Astra in arXiv:2611.37936v1 (where, after paired checks | +0.00 | — | — | — | discard at quick |
| [00363](rounds/00363.md) | Neon | Directly extends one measured parent repair stage of frozen Round 00081 (round_00081_symps_zo.py, &quot;Post-Selection-Stabilized Low-DOF NWS Parabolic + Landmark ZO&quot;, informed by Kunin | +0.00 | -0.07 | — | — | discard at development |
| [00362](rounds/00362.md) | Neon | Text-decomposed vision attention-head residual repair for Vision-Language dual encoders (TinyCLIP / CLIP ViTs), informed by Gandelsman, Efros, and Steinhardt (ICLR 2024), &quot;Interpre | +0.00 | — | — | — | discard at quick |
| [00361](rounds/00361.md) | Neon | Motivated by the Section 5.3 trajectory-analysis trace (arXiv:2611.37936v1, budgeted-proposal-diversity) showing that in unsolved trials agents repeatedly edited implicated tensors | -17.08 | — | — | — | discard at quick |
| [00360](rounds/00360.md) | Neon | Extend exactly one measured parent repair stage of frozen R81 (pinned in round_00081_symps_zo.py, where run_round_00081 builds priors = bn_moments(ep) + symmetries(ep) + structural | +0.00 | -0.05 | — | — | discard at development |
| [00359](rounds/00359.md) | Codex | Repair a spatial reversal in one output filter of a timestep-conditioned denoiser. Denoising Diffusion Probabilistic Models uses squared error against a spatially aligned noise tar | +0.00 | — | — | — | discard at quick |
| [00358](rounds/00358.md) | Codex | Keep one provisional weight repair off the task-score leaderboard until its bias companion is ready. Data-Free Quantization Through Weight Equalization and Bias Correction derives | +0.00 | — | — | — | discard at quick |
| [00357](rounds/00357.md) | Codex | Extend frozen R81’s measured Residual Stage 2, titled Post-Selection-Stabilized Low-DOF NWS Parabolic + Landmark ZO, with one standalone half-scale landmark. The pinned implementat | +0.00 | -0.07 | — | — | discard at development |
| [00356](rounds/00356.md) | Codex | Remove an anomalous common-mode component from one input slice of one SegFormer decoder fusion filter. SegFormer: Simple and Efficient Design for Semantic Segmentation with Transfo | +0.00 | — | — | — | discard at quick |
| [00355](rounds/00355.md) | Codex | Attenuate one input column of a verified downstream consumer and leave the producer untouched. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Mod | +0.00 | — | — | — | discard at quick |
| [00354](rounds/00354.md) | Codex | Extend only frozen R81’s BatchNorm moment-calibration stage with a standalone, one-coordinate bias-only proposal. R81’s sequential and early BN calibration proposals can change gai | +0.00 | — | — | — | discard at quick |
| [00353](rounds/00353.md) | Codex | Clip excess temporal curvature in one output filter of the stride-two acoustic stem. Robust Speech Recognition via Large-Scale Weak Supervision describes Whisper’s two width-three | +0.00 | — | — | — | discard at quick |
| [00352](rounds/00352.md) | Codex | Reserve one diagnostic call for terminal classifier demixing if a diagonal gain repair stalls. On Calibration of Modern Neural Networks distinguishes diagonal vector scaling from f | +0.00 | — | — | — | discard at quick |
| [00351](rounds/00351.md) | Codex | Extend only the landmark step of frozen R81’s Post-Selection-Stabilized Low-DOF NWS Parabolic + Landmark ZO stage. The pinned implementation measures discrete landmarks such as sig | +0.00 | -0.05 | — | — | discard at development |
| [00350](rounds/00350.md) | Codex | Transpose two feature coefficients in one row of the terminal image classifier. Git Re-Basin: Merging Models modulo Permutation Symmetries uses coordinated permutations to reorder | +0.00 | — | — | — | discard at quick |
| [00349](rounds/00349.md) | Codex | Keep one provisional affine-column repair if it restores the layer’s typical channel contribution on both fit halves without rotating the column’s output direction. Then test a cou | +0.00 | — | — | — | discard at quick |
| [00348](rounds/00348.md) | Codex | Extend only Phase 2c of frozen R81’s “Post-Selection-Stabilized Low-DOF NWS Parabolic + Landmark ZO.” The implementation tests at most one coupled move after finding two significan | +0.00 | -0.05 | — | — | discard at development |
| [00347](rounds/00347.md) | Codex | Reconstruct one anomalous learned absolute-position embedding row from the midpoint of its two immediate neighbors. An Image is Worth 16x16 Words: Transformers for Image Recognitio | +0.00 | — | — | — | discard at quick |
| [00346](rounds/00346.md) | Codex | Test a two-coefficient gain transfer in a verified affine consumer. The frozen R81 implementation, “Post-Selection-Stabilized Low-DOF NWS Parabolic + Landmark ZO,” supplies the ori | +0.00 | — | — | — | discard at quick |
| [00345](rounds/00345.md) | Codex | Extend exactly one R81 stage, Post-Selection-Stabilized Low-DOF NWS Parabolic + Landmark ZO, with a mean-preserving variant of its sign-flip landmark. The paper Layer Normalization | +0.00 | — | — | — | discard at quick |
| [00344](rounds/00344.md) | Codex | Test a mean-preserving repair for an isolated, high-leverage coefficient in a biased Linear layer. A Simple and Effective Pruning Approach for Large Language Models measures weight | +0.00 | — | — | 10.54% | discard at full |
| [00343](rounds/00343.md) | Codex | Use a two-family cascade at a verified CLIP-style visual readout. Learning Transferable Visual Models From Natural Language Supervision supplies the normalized image–text scoring r | +0.00 | — | — | — | discard at quick |
| [00342](rounds/00342.md) | Codex | Extend one stage of frozen R81, “Post-Selection-Stabilized Low-DOF NWS Parabolic + Landmark ZO.” The pinned implementation tests a discrete boost at a measured elastic axis. This p | +0.00 | +0.00 | — | — | discard at development |
| [00341](rounds/00341.md) | Codex | Repair a possible coordinate swap between the visual and text projections of a CLIP-style classifier. Learning Transferable Visual Models From Natural Language Supervision shows ho | +0.00 | — | — | — | discard at quick |
| [00340](rounds/00340.md) | Codex | Keep one provisional weight edit on a terminal classifier’s two-logit contrast, then test it with its analytically determined bias companion. “Weight Normalization: A Simple Repara | — | — | — | — | error at runner |
| [00339](rounds/00339.md) | Codex | Extend one landmark in frozen R81 Stage 2, “Post-Selection-Stabilized Low-DOF NWS Parabolic + Landmark ZO.” The pinned implementation tests a discrete sign flip along an eligible e | +0.00 | — | — | — | discard at quick |
| [00338](rounds/00338.md) | Codex | Try one fixed color cross-talk correction in a TAESD-like decoder&#x27;s terminal RGB convolution. Richard Zhang, Phillip Isola, and Alexei A. Efros&#x27;s paper “Colorful Image Colorization | +0.00 | — | — | — | discard at quick |
| [00337](rounds/00337.md) | Codex | Apply one central-difference correction to the consumer of an abnormal spatial signal. “Searching Central Difference Convolutional Networks for Face Anti-Spoofing” shows that subtr | +0.00 | +0.00 | — | — | discard at development |
| [00336](rounds/00336.md) | Codex | Extend only the landmark family in frozen R81 Stage 2, “Post-Selection-Stabilized Low-DOF NWS Parabolic + Landmark ZO.” The implementation tests discrete axis landmarks such as Boo | +0.00 | — | — | — | discard at quick |
| [00335](rounds/00335.md) | Codex | Test whether one output row of a terminal dense Conv2d has its 3×3 stencil reflected along the wrong spatial axis. Fully Convolutional Networks for Semantic Segmentation motivated | +0.00 | — | — | — | discard at quick |
| [00334](rounds/00334.md) | Codex | Reserve one fit read and one paired screen for a single-coordinate repair after a local row-gain family stalls. For a Linear or pointwise convolution row, solve the positive-gain f | +0.00 | — | — | — | discard at quick |
| [00333](rounds/00333.md) | Codex | Extend only R81’s Post-Selection-Stabilized Low-DOF NWS Parabolic + Landmark ZO stage with one additive landmark. The pinned implementation uses two fit halves for activation-based | +0.00 | — | — | — | discard at quick |
| [00332](rounds/00332.md) | Codex | Repair one impulsive interior tap in a speech Conv1d filter by moving it halfway toward the mean of its two adjacent taps. The paper “wav2vec 2.0: A Framework for Self-Supervised L | +0.00 | — | — | — | discard at quick |
| [00331](rounds/00331.md) | Codex | Keep a provisional FFN column attenuation in memory on the strength of an internal invariant, then nominate only the coupled repair. Attention Is All You Need describes the positio | +0.00 | — | — | — | discard at quick |
| [00330](rounds/00330.md) | Codex | Extend only frozen R81 Stage 2’s Boost4 landmark. The pinned implementation of Post-Selection-Stabilized Low-DOF NWS Parabolic + Landmark ZO tries Boost4 after a positive direction | +0.00 | +0.00 | — | — | discard at development |
| [00329](rounds/00329.md) | Codex | Remove one anomalous spatial frequency from one received 3×3 convolution stencil. Spectral Representations for Convolutional Neural Networks motivates separating a filter into spat | +0.00 | — | — | — | discard at quick |
| [00328](rounds/00328.md) | Codex | Follow the abnormal channel into a measured consumer and attenuate only that consumer’s input column, leaving the producer and its other consumers untouched. Batch Normalization: A | +0.00 | — | — | — | discard at quick |
| [00327](rounds/00327.md) | Codex | Extend only the frozen R81 Post-Selection-Stabilized Low-DOF NWS Parabolic + Landmark ZO stage’s sign-flip candidate family. R81 supplies the sign-flip landmark and two-fit localiz | +0.00 | — | — | — | discard at quick |
| [00326](rounds/00326.md) | Codex | Suppress one recurring false-winner logit through a single weight in a verified terminal Linear. Long-tail learning via logit adjustment shows how a class-specific logit offset can | +0.00 | — | — | — | discard at quick |
| [00325](rounds/00325.md) | Codex | Reserve the second repair family for a stall in the first family&#x27;s local replay. First try clipping one isolated coefficient in a received Linear row to the runner-up deviation fro | +0.00 | — | — | — | discard at quick |
| [00324](rounds/00324.md) | Codex | Extend only R81’s standalone Stage 2 localization-to-screen step with one atomic Boost4 candidate. The frozen implementation’s Post-Selection-Stabilized Low-DOF NWS Parabolic + Lan | +0.00 | -0.07 | — | — | discard at development |
| [00323](rounds/00323.md) | Codex | Remove one anomalous query bias that makes an attention head favor the same key across otherwise different queries. Attention Is All You Need gives the scaled dot-product rule. In | +0.00 | — | — | — | discard at quick |
| [00322](rounds/00322.md) | Codex | Stage one repair to an anomalous contrast channel in a Linear layer, then score only the coupled two-coefficient patch. SparseGPT: Massive Language Models Can Be Accurately Pruned | +0.00 | — | — | — | discard at quick |
| [00321](rounds/00321.md) | Codex | Extend only frozen R81’s standalone Stage 2 localization with one discrete repair candidate. Git Re-Basin: Merging Models modulo Permutation Symmetries shows why adjacent layers mu | +0.00 | — | — | — | discard at quick |
| [00320](rounds/00320.md) | Codex | Nominate one sparse spectral repair instead of fitting another screen-driven quadratic. Robust Principal Component Analysis? motivated separating sparse corruption from low-rank st | +0.00 | — | — | 10.53% | discard at full |
| [00319](rounds/00319.md) | Codex | Test whether one affine consumer is amplifying an abnormally large intermediate channel. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models sh | +0.00 | — | — | — | discard at quick |
| [00318](rounds/00318.md) | Codex | Extend only R81’s standalone Stage 2 localization with one sparse input-column repair. Reuse its target discovery, but check that a nonempty entry-level edit fits before buying dia | +0.00 | — | — | — | error at runner |
| [00317](rounds/00317.md) | Codex | Sparse CUR inpainting for isolated coefficient corruption. Flatten a Linear or Conv kernel into output rows, normalize magnitudes by robust row and column scales, and identify isol | +0.00 | — | — | — | discard at quick |
| [00316](rounds/00316.md) | Codex | Reserve three calls for additive weight repair when a local signed-gain repair stalls. The probe first checks, without a forward pass, whether any signed row gain can bring an anom | +0.00 | — | — | — | discard at quick |
| [00315](rounds/00315.md) | Codex | Extend only R81 Stage 2. Instead of applying a scalar landmark to a whole tensor, use split-fit input channel variances to locate a small set of output rows with excess gain, then | +0.00 | — | — | — | discard at quick |
| [00314](rounds/00314.md) | Codex | Treat isolated extreme weight entries as erasures and reconstruct them by gappy projection. A small orthogonal basis comes from unflagged rows of the same received tensor. The surv | +0.00 | — | — | — | discard at quick |
| [00313](rounds/00313.md) | Codex | Keep one provisional BatchNorm sign repair based on the dominant sign of ordinary-magnitude gains in the same layer. Do not require it to improve the task score on its own. If two | +0.00 | — | — | — | discard at quick |
| [00312](rounds/00312.md) | Codex | Extend only R81 Stage 2’s standalone multiplicative repair with one scalar-support attenuation trial. Stage 2 can exit before scoring when the static floor fails or the block alloc | +0.00 | — | — | — | discard at quick |
| [00311](rounds/00311.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00310](rounds/00310.md) | Codex | Localize a residual-return projection that consumes an abnormal intermediate channel. Read the projection input and the residual inputs at the current and next blocks. Nominate one | +0.00 | — | — | — | discard at quick |
| [00309](rounds/00309.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00308](rounds/00308.md) | Codex | Screen one symmetric two-row demixing edit in a feed-forward weight matrix. If two rows carry unusually strong, diffuse copies of each other, subtract a signed fraction of each row | — | — | — | — | error at runner |
| [00307](rounds/00307.md) | Codex | Reserve three calls for one cross-row FFN repair after a local row-gain diagnosis stalls. A victim row must lack a replicated extreme RMS gain on two coordinate folds, yet contain | +0.00 | — | — | — | discard at quick |
| [00306](rounds/00306.md) | Codex | Extend only R81 Stage 2&#x27;s residual localization with one bias-only repair direction. Use two original-model reads of the input to a repeated feed-forward closing projection. If one | +0.00 | — | — | — | discard at quick |
| [00305](rounds/00305.md) | Codex | Winsorize sparse coefficient spikes that are extreme relative to both their row and their column. Each selected coefficient is clipped to the more permissive of the two six-MAD bou | +0.00 | — | — | — | discard at quick |
| [00304](rounds/00304.md) | Codex | Stage a sparse weight repair in memory by clipping isolated coefficient spikes to a robust row-and-column envelope. Keep that provisional repair without a standalone score gate. Th | +0.00 | — | — | — | discard at quick |
| [00303](rounds/00303.md) | Codex | Extend only R81 Stage 2&#x27;s standalone residual gain repair with one row-group proposal. Reuse its module discovery and two fit-half input-moment reads. Instead of requiring a winnin | +0.00 | — | — | — | discard at quick |
| [00302](rounds/00302.md) | Codex | Replace spike-driven contributions in one bias-free or biased linear projection with a two-coordinate compensated edit. For up to 16 output rows, zero the coefficient on a replicat | +0.00 | — | — | — | discard at quick |
| [00301](rounds/00301.md) | Codex | Repair the consumer, not the producer. Find an input coordinate with unusually high variance on two disjoint fit halves. At each candidate consumer, use low-exposure output rows to | +0.00 | — | — | — | discard at quick |
| [00300](rounds/00300.md) | Codex | Extend R81 Stage 2&#x27;s standalone static block allocation with one row-energy projection. When a Linear input column dominates across two disjoint sets of output rows, bound each aff | +0.00 | — | — | — | discard at quick |
| [00299](rounds/00299.md) | Codex | Replace the magnitude distribution of one abnormally broad input column in a single biased affine layer. Normalize by each output row&#x27;s typical weight magnitude, map the suspect co | +0.00 | — | — | — | discard at quick |
| [00298](rounds/00298.md) | Codex | Reserve three calls for bias recentering after a local coefficient-tail repair stalls. The recorded diagnosis found replicated leverage but no feasible tail, and two other branches | +0.00 | — | — | — | discard at quick |
| [00297](rounds/00297.md) | Codex | Extend only R81 Stage 2&#x27;s input-channel leverage repair. The recorded branch found replicated leverage but produced no feasible tail. Instead of requiring a pre-existing tail mask, | -0.31 | — | — | — | discard at quick |
| [00296](rounds/00296.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00295](rounds/00295.md) | Codex | Keep one provisional feed-forward repair on the strength of an internal invariant. Halve the contracting weights on selected high-energy rows of one anomalous input column, then of | +0.00 | — | — | — | discard at quick |
| [00294](rounds/00294.md) | Codex | Extend only R81 Stage 2’s leverage-column support allocation. Use two fit reads to locate a replicated high-leverage input column in an R81-discovered contracting linear projection | +0.00 | — | — | 10.53% | discard at full |
| [00293](rounds/00293.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00292](rounds/00292.md) | Codex | Treat the FFN down-projection as the consumer of a potentially abnormal intermediate, not as a tensor that must be replaced wholesale. On two disjoint fit halves, look for the same | +0.00 | — | — | — | discard at quick |
| [00291](rounds/00291.md) | Codex | Extend only R81 Stage 2&#x27;s standalone residual-localization proposal family with one sparse weight-column repair. Reuse R81&#x27;s discovered targets and measure input-channel variance o | +0.00 | -0.05 | — | — | discard at development |
| [00290](rounds/00290.md) | Codex | Repair isolated weight impulses by replacing individual coefficients with a signed two-way median estimate from the received projection. This is a different edit from joint FFN con | +0.00 | — | — | — | discard at quick |
| [00289](rounds/00289.md) | Codex | Reserve three nonfinal calls for a second local repair family if the first cannot nominate an edit. The first family looks for a rare, replicated DC offset at an FFN output and cha | +0.00 | — | — | — | discard at quick |
| [00288](rounds/00288.md) | Codex | Extend only R81’s measured standalone Stage 2 FFN repair. Test whether a centered contraction that cannot fit as a dense edit can reach screening as a sparse one. Use two original- | +0.00 | — | — | — | discard at quick |
| [00287](rounds/00287.md) | Codex | Remove a suspected additive stripe from the weights of one linear projection. For a small minority of rows with unusually large signed means, subtract each row’s mean excess over t | +0.00 | — | — | — | discard at quick |
| [00286](rounds/00286.md) | Codex | Retain one provisional half-shrink of an FFN contraction column based on a replicated input-variance outlier, without asking whether the shrink helps on its own. Couple it to a bia | +0.00 | — | — | — | discard at quick |
| [00285](rounds/00285.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00284](rounds/00284.md) | Codex | Winsorize individual FFN down-projection weights whose magnitudes are abnormal in both their row and column and whose centered activation-weighted contributions dominate the same o | -0.91 | — | — | — | discard at quick |
| [00283](rounds/00283.md) | Codex | Localize a persistent FFN residual offset to the next block&#x27;s query projection, then halve one input column of that projection. Measure the residual step directly at architecture-m | +0.00 | — | — | — | discard at quick |
| [00282](rounds/00282.md) | Codex | Extend the Stage 2 FFN mean-offset repair to biasless down-projections. The recorded no-biased-projection branch could not express its correction as a bias edit. For one FFN input | +0.00 | — | — | — | discard at quick |
| [00281](rounds/00281.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00280](rounds/00280.md) | Codex | Reserve a bias-only FFN repair for a local column-contraction stall. On the first fit half, identify an unusually large column whose input is active and has a substantial mean. The | — | — | — | — | error at runner |
| [00279](rounds/00279.md) | Codex | Extend only R81 Stage 2&#x27;s residual FFN contraction proposal stage. Test whether a channel rejected by a variance-based gate instead contributes a large, replicated mean offset. Sub | +0.00 | — | — | — | discard at quick |
| [00278](rounds/00278.md) | Codex | Repair a suspect linear fan-in column by clipping only its out-of-envelope coefficients to row-specific robust bounds. Fold the removed mean contribution into the consumer bias usi | +0.00 | — | — | — | discard at quick |
| [00277](rounds/00277.md) | Codex | Keep one provisional attenuation of a diffuse FFN contraction column, then couple it to a bias correction. If the column changes by Δw and its mean on the first fit split is μ, set | +0.00 | — | — | — | discard at quick |
| [00276](rounds/00276.md) | Codex | Extend only R81 Stage 2 diffuse-column repair with a single tail-clipping candidate. The recorded sparse-offset branch returned no proposal. A specific alternative is that a feed-f | +0.00 | — | — | — | discard at quick |
| [00275](rounds/00275.md) | Codex | Subtract a replicated additive offset from a small set of input columns in one Linear, convolution, or Embedding weight tensor. Estimate the offsets independently on two halves of | +0.00 | — | — | — | discard at quick |
| [00274](rounds/00274.md) | Codex | Localize a replicated activation excess to a specific affine fan-in path before changing any weights. Use the next width-compatible module&#x27;s input statistics to check whether the e | +0.00 | — | — | — | discard at quick |
| [00273](rounds/00273.md) | Codex | Extend only R81 Stage 2 localization with one input-column attenuation on an existing Stage 2 Linear target. An isolated-spike detector can miss a column whose excess weight energy | +0.00 | — | — | — | discard at quick |
| [00272](rounds/00272.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00271](rounds/00271.md) | Codex | Reserve two calls for a different repair family when the local single-coordinate impulse diagnostic produces no defensible proposal. On an anomalous 4×4 affine-weight tile, compute | +0.00 | — | — | — | discard at quick |
| [00270](rounds/00270.md) | Codex | Extend only R81 Stage 2 standalone allocation. Replay its lean, static localization and block allocator on the received weights. If that path leaves an isolated Linear weight spike | +0.00 | — | — | 10.54% | discard at full |
| [00269](rounds/00269.md) | Codex | Nominate a sparse coefficient reconstruction, not another affine target ranking. Apply a fixed two-way Tukey median polish to received parameter tensors, with the first axis as row | +0.00 | — | — | — | discard at quick |
| [00268](rounds/00268.md) | Codex | Keep one provisional affine weight repair based on an internal weight-range invariant. In a biased Linear layer, shrink up to eight coefficients in one row whose magnitudes are at | +0.00 | — | — | — | discard at quick |
| [00267](rounds/00267.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00266](rounds/00266.md) | Codex | Apply a sparse bias-only counterterm at one affine consumer. When one input channel has a large, stable mean offset on two fit splits, subtract half of its implied output offset fr | +0.00 | — | — | — | discard at quick |
| [00265](rounds/00265.md) | Codex | Localize a consumer-side gain fault before considering a producer edit. Find a plausible affine consumer and its next channel-aligned affine stage. On two disjoint fit batches, loo | +0.00 | — | — | — | discard at quick |
| [00264](rounds/00264.md) | Codex | Extend R81&#x27;s Stage 2 weight-block repair with one standalone, donor-free shrinkage direction. Instead of filling missing coefficients from another producer, cap a sparse set of alr | +0.00 | — | — | — | discard at quick |
| [00263](rounds/00263.md) | Codex | Inpaint isolated weight coefficients from matching rows or filters. Find coefficients that are at least 10 robust scales from both their row center and the corresponding coordinate | +0.00 | — | — | — | discard at quick |
| [00262](rounds/00262.md) | Codex | Reserve a three-call switch to sparse producer-row de-mixing when the center-preserving BN affine family has no admissible diagnostic at a suspected locus. The recorded unsupported | +0.00 | — | — | — | discard at quick |
| [00261](rounds/00261.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00260](rounds/00260.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00259](rounds/00259.md) | Codex | Stage a sparse repair to one biased Linear row, then couple it to a bias correction that preserves the row&#x27;s output at the observed input mean. The first fit half selects and freez | +0.00 | — | — | — | discard at quick |
| [00258](rounds/00258.md) | — | No frozen proposal | — | — | — | — | error at runner |
| [00257](rounds/00257.md) | — | Route a centered key gain, a synthesis phase exchange, or an RGB polarity reversal | +0.00 | — | — | — | discard at quick |
| [00256](rounds/00256.md) | — | Does a live attention read earn its call when ranking two key-row repairs? | +0.00 | — | — | — | discard at quick |
| [00255](rounds/00255.md) | — | Does the attention norm-product cue follow a relabeled key lane? | +0.00 | — | — | — | discard at quick |
| [00254](rounds/00254.md) | — | Undo an exchanged pair of waveform decoder phases | +0.00 | — | — | — | discard at quick |
| [00253](rounds/00253.md) | — | Trace a single RGB polarity reversal through the stem | +0.00 | — | — | — | discard at quick |
| [00252](rounds/00252.md) | — | Repair two signed FFN outputs before they enter the residual stream | +0.00 | — | — | — | discard at quick |
| [00251](rounds/00251.md) | — | Route one traced inverse or replay the frozen parent | +0.00 | — | — | — | discard at quick |
| [00250](rounds/00250.md) | — | Do coactive FFN lanes make a swap look useful when it does nothing? | +0.00 | — | — | — | discard at quick |
| [00249](rounds/00249.md) | — | Distinguish attention gain damage from a harmless change of basis | +0.00 | — | — | — | discard at quick |
| [00248](rounds/00248.md) | — | Undo one reflected RGB stencil without changing its gain | +0.00 | — | — | — | discard at quick |
| [00247](rounds/00247.md) | — | Trace one reversed GELU discriminator lane to its logit | +0.00 | — | — | — | discard at quick |
| [00246](rounds/00246.md) | — | Undo a signed gate and down swap on the same two lanes | +0.00 | — | — | — | discard at quick |
| [00245](rounds/00245.md) | — | Route three corroborated repairs, with frozen-parent replay | +0.00 | — | — | — | discard at quick |
| [00244](rounds/00244.md) | — | Does typical FFN activity rank sparse wiring repairs better than average activity? | +0.00 | — | — | — | discard at quick |
| [00243](rounds/00243.md) | — | Can split-view norm matching recover a three-lane MLP miswire? | +0.00 | — | — | — | discard at quick |
| [00242](rounds/00242.md) | — | Reconstruct an erased RGB filter plane from running moments | +0.00 | — | — | — | discard at quick |
| [00241](rounds/00241.md) | — | Trace a signed gain error in one absolute-position row | +0.00 | — | — | — | discard at quick |
| [00240](rounds/00240.md) | — | Repair crossed up rows and down columns together | +0.00 | — | — | — | discard at quick |
| [00239](rounds/00239.md) | — | Route three sparse repairs with an exact trigger-off replay | +0.00 | — | — | — | discard at quick |
| [00238](rounds/00238.md) | — | Does lane covariance identify the useful attention donor? | +0.00 | — | — | — | discard at quick |
| [00237](rounds/00237.md) | — | Does a crossed attention signature identify the right donor? | +0.00 | — | — | — | discard at quick |
| [00236](rounds/00236.md) | — | Restore a missing uniform coefficient in a Conv–BN stem | +0.00 | — | — | 10.54% | discard at full |
| [00235](rounds/00235.md) | — | Keep other EnCodec edits only if they help after a gain swap | +0.00 | — | — | — | error at runner |
| [00234](rounds/00234.md) | — | Trace a signed swap through a gated MLP | +0.00 | +0.00 | — | — | discard at development |
| [00233](rounds/00233.md) | — | Route a value/output swap or a replicated Conv1d bias repair | +0.00 | — | — | — | discard at quick |
| [00232](rounds/00232.md) | — | Rank the same attention repairs by live value spread or weight norm | +0.00 | — | — | — | discard at quick |
| [00231](rounds/00231.md) | — | Test a value/output swap against a function-preserving relabel | +0.00 | — | — | — | discard at quick |
| [00230](rounds/00230.md) | — | Reconstruct one missing temporal phase in a waveform decoder | +0.00 | — | — | — | discard at quick |
| [00229](rounds/00229.md) | — | Undo a reciprocal EnCodec gain exchange | +0.00 | — | — | — | error at runner |
| [00228](rounds/00228.md) | — | Trace a signed channel swap into the next residual boundary | +0.00 | +0.00 | — | — | discard at development |
| [00227](rounds/00227.md) | — | Route two affine repairs and keep Moment on a tie | -3.21 | -3.41 | — | 8.49% | discard at full |
| [00226](rounds/00226.md) | — | Does a dominant input direction hide a Q/K row repair? | -3.36 | — | — | — | discard at quick |
| [00225](rounds/00225.md) | — | Does a query-bias spike steer attention toward the wrong keys? | -3.36 | — | -0.83 | — | discard at fresh |
| [00224](rounds/00224.md) | — | Does one aligned Conv1d tap explain the channel outlier? | -9.59 | — | — | — | discard at quick |
| [00223](rounds/00223.md) | — | Re-read the classifier after a LayerNorm sign repair | -9.59 | — | — | — | discard at quick |
| [00222](rounds/00222.md) | — | Rank the downstream response to a staged repair | -9.59 | — | — | — | discard at quick |
| [00221](rounds/00221.md) | — | Route on a live affine fault signature | -12.99 | — | — | — | discard at quick |
| [00220](rounds/00220.md) | — | Rank class-row swaps before top-1 hides the evidence | -12.99 | — | — | — | discard at quick |
| [00219](rounds/00219.md) | — | Undo a crossed pair of absolute position rows | -12.99 | -3.18 | — | — | discard at development |
| [00218](rounds/00218.md) | — | Does a Conv1d channel&#x27;s DC offset come from its bias? | -13.17 | — | — | — | discard at quick |
| [00217](rounds/00217.md) | — | Does a neutral trunk repair reveal a different class-row swap? | -13.17 | — | — | — | discard at quick |
| [00216](rounds/00216.md) | — | Open the R76 trace with an activation-only prefix | -13.17 | — | — | — | discard at quick |
| [00215](rounds/00215.md) | — | Route only when Moment leaves room | -2.40 | — | — | — | discard at quick |
| [00214](rounds/00214.md) | — | Do neighboring tokens rank Q/K repairs better? | -2.40 | — | — | — | discard at quick |
| [00213](rounds/00213.md) | — | Undo reciprocal leakage between query and key rows | -2.40 | -3.18 | -9.53 | 8.33% | discard at full |
| [00212](rounds/00212.md) | — | Divide out the stored gain before ranking Conv1d repairs | -4.45 | — | — | — | discard at quick |
| [00211](rounds/00211.md) | — | Re-read BatchNorm fingerprints after a neutral convolution repair | -4.45 | — | — | — | discard at quick |
| [00210](rounds/00210.md) | — | Hold the activation read fixed when crossing rank and staging | -4.45 | — | — | — | discard at quick |
| [00209](rounds/00209.md) | — | Freeze Moment first and spend specialist calls only on a weight cue | -5.77 | — | — | — | discard at quick |
| [00208](rounds/00208.md) | — | Remove sequence offsets before ranking signed Q/K repairs | -5.77 | — | — | — | discard at quick |
| [00207](rounds/00207.md) | — | Reverse a crossed input-channel fingerprint in one attention projection | -5.77 | — | +0.00 | — | discard at fresh |
| [00206](rounds/00206.md) | — | Does a Conv1d gain outlier persist across audio windows? | -5.77 | — | — | — | discard at quick |
| [00205](rounds/00205.md) | — | Does a muted feed-forward lane hide excess downstream gain? | -5.77 | — | — | — | discard at quick |
| [00204](rounds/00204.md) | — | Cross rank and staging with one fixed prefix and one shared menu | -5.77 | -3.02 | — | — | discard at development |
| [00203](rounds/00203.md) | — | Admit a specialist only on a directly paired win over Moment | -1.68 | — | — | — | discard at quick |
| [00202](rounds/00202.md) | — | Cap high-norm token leverage in Q/K repair ranking | -1.68 | — | — | — | discard at quick |
| [00201](rounds/00201.md) | — | Undo a three-channel cycle at a feed-forward interface | -1.58 | — | — | — | error at runner |
| [00200](rounds/00200.md) | — | Match Conv1d activation and filter magnitude before choosing a channel | +1.43 | -6.05 | — | 6.68% | discard at full |
| [00199](rounds/00199.md) | — | Does an edited read disambiguate a signed row swap? | -1.36 | — | — | — | discard at quick |
| [00198](rounds/00198.md) | — | Re-read both orientations of a neutral Q/K repair | -1.36 | — | — | — | discard at quick |
| [00197](rounds/00197.md) | — | Route only when the specialist wins a fresh comparison | +2.79 | — | — | — | discard at quick |
| [00196](rounds/00196.md) | — | Does input covariance improve Q/K remap ranking? | +2.79 | — | — | — | discard at quick |
| [00195](rounds/00195.md) | — | Return exchanged key/value rows to their original roles | +2.79 | — | -22.12 | — | discard at fresh |
| [00194](rounds/00194.md) | — | Separate Conv1d channel variation from constant offsets | -32.71 | — | — | — | discard at quick |
| [00193](rounds/00193.md) | — | Does a neutral gain repair expose a second polarity fault? | -32.71 | — | — | — | discard at quick |
| [00192](rounds/00192.md) | — | Does an activation-ranked Q/K repair reveal a second repair? | +2.79 | -1.74 | — | — | discard at development |
| [00191](rounds/00191.md) | — | Route from the native nominee | -0.04 | — | — | — | discard at quick |
| [00190](rounds/00190.md) | — | Make a specialist beat the fallback before routing | +0.00 | — | — | — | discard at quick |
| [00189](rounds/00189.md) | — | Route a screened specialist or defer to Moment + margin | +0.00 | +1.36 | — | 8.65% | discard at full |
| [00188](rounds/00188.md) | — | Zero-Pass Discrete Symmetry Staging + Post-Selection-Stabilized Low-DOF NWS Parabolic ZO (SymPS-ZO) | — | — | — | 10.54% | keep at full |
| [00187](rounds/00187.md) | — | Preregistered Weight-Only Ranking Control (ENABLE_ACTIVATION_WEIGHTED_RANKING = False) | — | — | — | 9.52% | keep at full |
| [00186](rounds/00186.md) | — | Route a screened specialist or defer to Moment + margin | — | +30.07 | — | 8.65% | keep at full |
| [00184](rounds/00184.md) | — | Route from the native nominee | — | +11.77 | — | — | error at runner |
| [00183](rounds/00183.md) | — | Make a specialist beat the fallback before routing | — | +30.07 | — | — | error at runner |
| [00182](rounds/00182.md) | — | Route a screened specialist or defer to Moment + margin | — | +30.07 | — | — | error at runner |
| [00181](rounds/00181.md) | — | Rank the same Q/K repairs with and without activation evidence | — | +1.84 | — | — | discard at development |
| [00180](rounds/00180.md) | — | Transfer Q/K row polarity with a wrong-anchor control | — | +0.00 | +0.00 | — | discard at fresh |
| [00179](rounds/00179.md) | — | Read audio Conv1d evidence along the channel axis | — | +0.00 | — | — | discard at development |
| [00178](rounds/00178.md) | — | Read the residual interface after a neutral repair | — | +0.00 | — | — | discard at development |
| [00177](rounds/00177.md) | — | R76 matched staging and ranking factorial | — | +0.00 | — | — | discard at development |
| [00176](rounds/00176.md) | — | Cap replicated activation spread without changing the fitted mean | +0.33 | — | — | — | discard at quick |
| [00175](rounds/00175.md) | — | Remove the fit-invisible part of a native classifier repair | +0.00 | — | — | — | discard at quick |
| [00174](rounds/00174.md) | — | Transfer few-shot head corrections to unseen class rows | +0.00 | — | — | — | discard at quick |
| [00173](rounds/00173.md) | — | Take a stronger coordinate only where native repairs agree | +0.00 | — | — | — | discard at quick |
| [00172](rounds/00172.md) | — | Revert coordinates where native repairs disagree on direction | +0.00 | — | — | — | discard at quick |
| [00171](rounds/00171.md) | — | Cancel mean drift from a native affine repair | +2.25 | — | — | — | discard at quick |
| [00170](rounds/00170.md) | — | Dampen outward row growth without damping rotation | +0.00 | — | — | — | discard at quick |
| [00169](rounds/00169.md) | — | Nominate few-shot repairs on the scored class labels | +0.00 | — | — | — | discard at quick |
| [00168](rounds/00168.md) | — | Cap a native repair&#x27;s overshoot on one input slot | +0.00 | — | — | — | discard at quick |
| [00167](rounds/00167.md) | — | Cap oversized row updates in a native repair | +1.31 | — | — | — | discard at quick |
| [00166](rounds/00166.md) | — | Remove one copied component from a weight row | +0.00 | — | — | — | discard at quick |
| [00165](rounds/00165.md) | — | Trade one module repair for another under the edit cap | +0.00 | — | — | — | discard at quick |
| [00164](rounds/00164.md) | — | Reverse one convolution tap with replicated polarity evidence | +0.00 | — | — | — | discard at quick |
| [00163](rounds/00163.md) | — | Undo one fractional rotation of convolution outputs | +0.00 | — | — | — | discard at quick |
| [00162](rounds/00162.md) | — | Keep the leading direction of a native repair | +0.00 | — | — | — | discard at quick |
| [00161](rounds/00161.md) | — | Repair intersecting gains on one weight tensor | +0.00 | — | — | — | discard at quick |
| [00160](rounds/00160.md) | — | Repair a normalization bias when its gain is intact | +0.00 | — | — | — | discard at quick |
| [00159](rounds/00159.md) | — | Estimate an input gain without letting one output row dominate | +0.00 | — | — | — | discard at quick |
| [00158](rounds/00158.md) | — | Refit a weight-normalization gain against its own filter norm | +0.00 | — | — | — | discard at quick |
| [00157](rounds/00157.md) | — | Widen a probe only when every screen score is unchanged | +0.01 | — | — | — | discard at quick |
| [00156](rounds/00156.md) | — | Limit the influence of hard images on the spatial refit | +0.00 | — | — | — | discard at quick |
| [00155](rounds/00155.md) | — | Localize one convolution coefficient from two moments | +0.00 | — | — | — | discard at quick |
| [00154](rounds/00154.md) | — | Remove only the harmful part of a shared embedding offset | +0.00 | — | — | — | discard at quick |
| [00153](rounds/00153.md) | — | Split a reciprocal classifier correction across both rows | +0.00 | — | — | — | discard at quick |
| [00152](rounds/00152.md) | — | Repair one visual projection column by replaying cosine logits | +0.00 | — | — | — | discard at quick |
| [00151](rounds/00151.md) | — | Refit Moment against rivals that surface after repair | +0.00 | — | — | — | discard at quick |
| [00150](rounds/00150.md) | — | Recover a spatial readout through channel mixing | +0.00 | — | — | — | discard at quick |
| [00149](rounds/00149.md) | — | Fit reconstruction to the scored pixel grid | — | — | — | — | error at runner |
| [00148](rounds/00148.md) | — | Correct one isolated attention projection gain | — | — | — | — | error at runner |
| [00147](rounds/00147.md) | — | Fit the spatial readout without an unsavable bias | — | — | — | — | error at runner |
| [00146](rounds/00146.md) | — | Isolate one token discriminant row against the full vocabulary | — | — | — | — | error at runner |
| [00145](rounds/00145.md) | — | Restore erased terminal LayerNorm gains from their inputs | — | — | — | — | error at runner |
| [00144](rounds/00144.md) | — | Repair one terminal normalization channel | — | — | — | — | error at runner |
| [00143](rounds/00143.md) | — | Scale terminal token features around their received mean | +0.00 | — | — | — | discard at quick |
| [00142](rounds/00142.md) | — | Fit a gain on the terminal token normalization | +0.17 | — | — | — | discard at quick |
| [00141](rounds/00141.md) | — | Pack more classifier columns by removing shared logit shifts | +0.00 | — | — | — | discard at quick |
| [00140](rounds/00140.md) | — | Fit a spatial repair without refitting the skip path | +0.00 | — | — | — | discard at quick |
| [00139](rounds/00139.md) | — | Refit the classifier columns that survive the edit cap | +0.00 | — | — | — | discard at quick |
| [00138](rounds/00138.md) | — | Repair position embeddings on their inferred 2D grid | +0.00 | — | — | — | discard at quick |
| [00137](rounds/00137.md) | — | Rebalance token priors after softmax renormalizes | +0.00 | — | — | — | discard at quick |
| [00136](rounds/00136.md) | — | Account for both norms when fitting a cosine repair | +0.00 | — | — | — | discard at quick |
| [00135](rounds/00135.md) | — | Fit CTC readouts to alignment probabilities | +0.00 | — | — | — | discard at quick |
| [00134](rounds/00134.md) | — | Fit through a verified clipped spatial readout | +0.00 | — | — | — | discard at quick |
| [00133](rounds/00133.md) | — | Repair a classifier row&#x27;s gain without refitting its direction | — | — | — | — | error at runner |
| [00132](rounds/00132.md) | — | Find classifier repair steps between decision crossings | — | — | — | — | error at runner |
| [00131](rounds/00131.md) | — | Preserve slack in Moment&#x27;s paired-margin fit | +0.00 | — | — | — | discard at quick |
| [00130](rounds/00130.md) | — | Preserve mean logits in a biasless token readout | +0.00 | — | — | — | discard at quick |
| [00129](rounds/00129.md) | — | Recover a reciprocal channel swap below Moment’s layer threshold | +0.00 | — | — | — | discard at quick |
| [00128](rounds/00128.md) | — | Match only convolution channel moves that replicate | +0.17 | — | — | — | discard at quick |
| [00127](rounds/00127.md) | — | Spend the classifier edit budget on decision crossings | — | — | — | — | error at runner |
| [00126](rounds/00126.md) | — | Invert one classifier feature gain | — | — | — | — | error at runner |
| [00125](rounds/00125.md) | — | Recover the spatial readout&#x27;s convolution geometry | +0.00 | — | — | — | discard at quick |
| [00124](rounds/00124.md) | — | Center the spatial ridge penalty on the received kernel | +0.00 | — | — | — | discard at quick |
| [00123](rounds/00123.md) | — | Give a contextual readout the first shot at the remaining calls | +0.00 | — | — | — | discard at quick |
| [00122](rounds/00122.md) | — | Roll back a jointly harmful Moment edit | -0.05 | — | — | — | discard at quick |
| [00121](rounds/00121.md) | — | Nominate on replicated, tail-trimmed paired contrasts | +0.00 | — | — | — | discard at quick |
| [00120](rounds/00120.md) | — | Pick the second readout weight from the residual | +0.00 | — | — | — | discard at quick |
| [00119](rounds/00119.md) | — | Undo one transposed input-feature pair at the classifier | +0.00 | — | — | — | discard at quick |
| [00118](rounds/00118.md) | — | Fit one convolution input gain with the exact variance response | +0.00 | — | — | — | discard at quick |
| [00117](rounds/00117.md) | — | Recalibrate only BatchNorm channels with a replicated shift | +0.00 | — | — | — | discard at quick |
| [00116](rounds/00116.md) | — | Reconstruct an isolated weight spike from an intact row | +0.00 | — | — | — | discard at quick |
| [00115](rounds/00115.md) | — | Invert one shared convolution gain from BatchNorm moments | +0.00 | — | — | — | discard at quick |
| [00114](rounds/00114.md) | — | Test two sibling repairs that lose on their own | +0.00 | — | — | — | discard at quick |
| [00113](rounds/00113.md) | — | Extend a winning Moment repair by a fitted step | +0.30 | +0.14 | — | — | error at runner |
| [00112](rounds/00112.md) | — | Try the opposite half-step of a losing Moment repair | +0.00 | — | — | — | discard at quick |
| [00111](rounds/00111.md) | — | Leave one module out of a winning Moment repair | +0.00 | — | — | — | discard at quick |
| [00110](rounds/00110.md) | — | Compose repairs that help different examples | +0.04 | — | — | — | discard at quick |
| [00109](rounds/00109.md) | — | Backtrack one winning Moment repair | +0.00 | — | — | — | discard at quick |
| [00108](rounds/00108.md) | — | Split one losing Moment repair into complementary row patches | +0.00 | — | — | — | discard at quick |
| [00107](rounds/00107.md) | — | Fit fractional steps from paired block probes | +0.17 | +0.04 | +0.00 | — | discard at fresh |
| [00106](rounds/00106.md) | — | Decode a sparse repair from eight paired sign probes | +0.02 | — | — | — | discard at quick |
| [00105](rounds/00105.md) | — | Repair one classifier bias at a replicated decision threshold | +0.00 | — | — | — | discard at quick |
| [00104](rounds/00104.md) | — | Remove replicated additive offsets from weight slices | +0.00 | — | — | — | discard at quick |
| [00103](rounds/00103.md) | — | Undo one reciprocal classifier row swap | +0.00 | — | — | — | discard at quick |
| [00102](rounds/00102.md) | — | Reconstruct one erased weight rectangle | +0.00 | — | — | — | discard at quick |
| [00101](rounds/00101.md) | — | Confirm one accuracy-tied repair with better log loss | +0.00 | — | — | — | discard at quick |
| [00100](rounds/00100.md) | — | Undo one localized convolution input sign inversion | -0.05 | — | — | — | discard at quick |
| [00099](rounds/00099.md) | — | Reclaim duplicate Moment screens | +0.00 | — | — | — | discard at quick |
| [00098](rounds/00098.md) | — | Undo one replicated center-tap swap | +0.00 | — | — | — | discard at quick |
| [00097](rounds/00097.md) | — | Rescreen two Moment finalists on disjoint examples | -0.01 | — | — | — | discard at quick |
| [00096](rounds/00096.md) | — | Attenuate an anomalous spatial band in one convolution | +0.00 | — | — | — | discard at quick |
| [00095](rounds/00095.md) | — | Deflate one spectral spike in a repeated projection | +0.00 | — | — | — | discard at quick |
| [00094](rounds/00094.md) | — | Graft unused coordinates onto the Moment leader | +0.00 | — | — | — | discard at quick |
| [00093](rounds/00093.md) | — | Test the midpoint of two overlapping Moment repairs | +0.00 | — | — | — | discard at quick |
| [00092](rounds/00092.md) | — | Rank Moment finalists by paired gain minus one SE | +0.00 | — | — | — | discard at quick |
| [00091](rounds/00091.md) | — | Can a losing pool hide a winning singleton? | +0.15 | — | — | — | discard at quick |
| [00090](rounds/00090.md) | — | Route the same LayerScale specialist early or after Moment | +0.15 | — | — | — | discard at quick |
| [00089](rounds/00089.md) | — | Universal Residual-Gate Adaptive Group-Testing &amp; Closed-Form 3-Point Parabolic Branch Scaling (LayerScaleBisect-SymPS) | +14.91 | +7.79 | +0.00 | — | discard at fresh |
| [00088](rounds/00088.md) | — | Adaptive Binary Group-Testing Over Universal Residual Branch Gates (GroupBisect-SymPS) | +14.91 | +7.79 | +0.00 | — | discard at fresh |
| [00087](rounds/00087.md) | — | Zero-Extra-Read Closed-Form Interface Procrustes &amp; Output-Row Assignment (ProcrustesInterface-SymPS) | +14.91 | +7.79 | +0.00 | — | discard at fresh |
| [00086](rounds/00086.md) | — | Parent-Safe Staged BN Cascade + Guarded Compound Pairing on Clean SymPS-ZO (StagedCompound-SymPS) | +14.91 | +7.79 | +0.00 | — | discard at fresh |
| [00085](rounds/00085.md) | — | Risk-Controlled Fixed-Sequence Early Routing &amp; Compound-Fault Staging (LTT-EarlyCompoundSym) | +14.72 | +7.54 | — | — | discard at development |
| [00084](rounds/00084.md) | — | Diagnostic-Evidence-Gated Early Routing &amp; Intertwiner Compound-Fault Staging (EarlyRoute-CompoundSym) | +15.21 | +7.68 | — | — | discard at development |
| [00083](rounds/00083.md) | — | Closed-Form Diagonal Per-Channel, Bias, Norm &amp; Sparse-Spike Repair on Top of SymPS-ZO (SmoothSym-ZO) | +14.74 | +7.77 | +0.00 | — | discard at fresh |
| [00082](rounds/00082.md) | — | Autoresearch Round 00082 — Split-Screen Out-of-Sample Validated `SymPS-ZO` + GQA &amp; `MultiheadAttention` Zero-Pass Symmetries (`SplitSymPS-ZO`) | +14.60 | +7.29 | +0.00 | — | discard at fresh |
| [00081](rounds/00081.md) | — | Autoresearch Round 00081 — Zero-Pass Discrete Symmetry Staging + Post-Selection-Stabilized Low-DOF NWS Parabolic ZO (`SymPS-ZO`) | +15.06 | +7.84 | +0.00 | — | discard at fresh |
| [00080](rounds/00080.md) | — | Autoresearch Round 00080 — Conservation-Law Discrete Symmetry Bank + Guarded Post-Repair Interface Recalibration (`ConsLaw-SymZO`) | +14.31 | — | — | — | discard at quick |
| [00079](rounds/00079.md) | — | Autoresearch Round 00079 — TIES-Trim Elastic Composition for Parent-First Residual `CorrobSym-ZO` (`TIES-CorrobSym`) | +14.31 | — | — | — | discard at quick |
| [00078](rounds/00078.md) | — | Autoresearch Round 00078 — Parent-First Residual `CorrobSym-ZO` with Width-Invariant Fan-In Peer Grouping &amp; SNR-Preserving Leader Guard | +14.31 | — | — | — | discard at quick |
| [00077](rounds/00077.md) | — | Autoresearch Round 00077 — Weight-Symmetry Staging + Peer-Stat Next-Block Corroborated Discrete Landmark Repair (`CorrobSym-ZO`) | +14.52 | +5.94 | — | — | discard at development |
| [00076](rounds/00076.md) | — | Autoresearch Round 00076 — Preregistered Weight-Only Ranking Control (`ENABLE_ACTIVATION_WEIGHTED_RANKING = False`) | +14.31 | — | — | — | discard at quick |
| [00075](rounds/00075.md) | — | Autoresearch Round 00075 — Preregistered Greedy Acceptance Control (`ENABLE_PROVISIONAL_STAGING = False`) | +0.21 | — | — | — | discard at quick |
| [00074](rounds/00074.md) | — | Autoresearch Round 00074 — Corrected Combined Candidate A Repeat (`StagedSym-LAP` with Upfront Byte-Bounded Raw Reads) | +0.00 | — | — | — | discard at quick |
| [00073](rounds/00073.md) | — | Autoresearch Round 00073 — Candidate A: Provisional Invariant Staging + Activation-Weighted Discrete Symmetry Recovery (`StagedSym-LAP`) | — | — | — | — | error at runner |
| [00067](rounds/00067.md) | — | Repair-Aware Residual Localization + NWS-Trimmed Elastic Composition + Grouped-MEAZO ZO | +1.27 | +3.05 | +0.00 | — | discard at fresh |
| [00066](rounds/00066.md) | — | Elastic-Budget Cross-Layer Localization + Soft-MAP BUP-TR ZO | +1.75 | +1.71 | +3.31 | — | discard at fresh |
| [00065](rounds/00065.md) | — | Structural-Onset Localization + Momentum Subspace Trust-Region ZO (MpSub) | +0.75 | +1.75 | +17.08 | — | discard at fresh |
| [00064](rounds/00064.md) | — | Reference-Free Activation-Shift Localization + Block-Wise CurvZO | +0.33 | — | — | — | discard at quick |
| [00063](rounds/00063.md) | — | Peer-Role Onset Localization + Adaptive Bayesian Subspace ZO | +0.41 | — | — | — | discard at quick |
| [00062](rounds/00062.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00061](rounds/00061.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00060](rounds/00060.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00059](rounds/00059.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00058](rounds/00058.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00057](rounds/00057.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00056](rounds/00056.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00055](rounds/00055.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00054](rounds/00054.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00053](rounds/00053.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00052](rounds/00052.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00051](rounds/00051.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00050](rounds/00050.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00049](rounds/00049.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00048](rounds/00048.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00047](rounds/00047.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00046](rounds/00046.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00045](rounds/00045.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00044](rounds/00044.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00043](rounds/00043.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00042](rounds/00042.md) | — | Autoresearch Round 00042 — Reference-Free BLINK-Shift Localization + 2D Subspace Approximate Hessian ZO (ZO-SAH) | +0.65 | — | — | — | discard at quick |
| [00041](rounds/00041.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00040](rounds/00040.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00039](rounds/00039.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00038](rounds/00038.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00037](rounds/00037.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00036](rounds/00036.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00035](rounds/00035.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00034](rounds/00034.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00033](rounds/00033.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00032](rounds/00032.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00031](rounds/00031.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00030](rounds/00030.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00029](rounds/00029.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00028](rounds/00028.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00027](rounds/00027.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00026](rounds/00026.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00025](rounds/00025.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00024](rounds/00024.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00023](rounds/00023.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00022](rounds/00022.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00021](rounds/00021.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00020](rounds/00020.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00019](rounds/00019.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00018](rounds/00018.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00017](rounds/00017.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00016](rounds/00016.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00015](rounds/00015.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00014](rounds/00014.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00013](rounds/00013.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00012](rounds/00012.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00011](rounds/00011.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00010](rounds/00010.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00009](rounds/00009.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00008](rounds/00008.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00007](rounds/00007.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00006](rounds/00006.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00005](rounds/00005.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00004](rounds/00004.md) | — | Autoresearch Round 00004 — Activation-Hinted Control-Variate Zeroth-Order Descent (CV-ZOD) | +0.59 | — | — | — | discard at quick |
| [00003](rounds/00003.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00002](rounds/00002.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00001](rounds/00001.md) | — | Runner error before scoring | — | — | — | — | error at runner |
| [00000](waves/search-protocol.md) | — | Frozen Moment + margin | — | — | — | 7.44% | baseline |

Source and executable snapshots from earlier waves remain under [checkpoints](checkpoints). Verify a published executable with sha256sum -c SHA256SUMS in its checkpoint directory.
