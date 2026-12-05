# Hebbian failure reproductions

These two historical failures can be reproduced without Codex, a GPU, model weights, or benchmark data. From the repository root, run this diagnostic with Python and NumPy installed.

```sh
python3 -B harnesses/autoresearch/check_live_failure_fixtures.py
```

## R308 solver failure on tasks 21 and 31

Both development trials returned the same Python exception. The solver zipapp name and line numbers are kept below. The host-specific temporary directory prefix was removed.

```text
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "baseline.pyz/__main__.py", line 17, in <module>
  File "baseline.pyz/_btw_feature_00308.py", line 176, in main
  File "baseline.pyz/__main__.py", line 10, in _shared
  File "baseline.pyz/_btw_shared_episode.py", line 152, in shared_episode
  File "baseline.pyz/_btw_shared_r81_search.py", line 1676, in run_round_00081
  File "baseline.pyz/_btw_shared_episode.py", line 109, in before
  File "baseline.pyz/_btw_feature_00308.py", line 121, in probe
  File "baseline.pyz/_btw_feature_00308.py", line 18, in _spread
TypeError: only integer scalar arrays can be converted to a scalar index
```

Line 121 calls `_spread(targets, 16)`. The candidate builds `targets` as a Python list of tensor names. With more than 16 targets, the unchanged helper in the fixture tries to index that list with a NumPy array. The fixture uses 17 synthetic names to reach precisely that branch. [Public R308 round record](../../research/autoresearch/rounds/00308.md)

The native packager detects this list-and-array indexing pattern before writing a solver archive. The campaign author then replaces only the offending subscript with a scalar gather for Python lists and runs the packager again. The receipt records the original and corrected source hashes. This uses no extra Codex turn or evaluator calls. The regression checks the original exception, the corrected helper and two independently valid ways of writing the sampler.

## R311 author validation failure

The exact rejected `primary_source` value from the authored JSON was

```text
https://arxiv.org/abs/0805.4471 — Candès and Recht, Exact Matrix Completion via Convex Optimization. The proposal borrows the low-rank completion premise and uses a closed-form block reconstruction, not the paper's convex solver or its recovery guarantee.
```

The production validator raised `AuthorFailure` with this exact message.

```text
The proposal needs a primary research source URL
```

At the time of R311, the validator required a bare HTTPS URL without whitespace. The current validator extracts the single URL from the uploaded citation. The regression verifies the canonical URL and preserves the author’s explanation in the proposal and receipt. The accompanying native-author checks cover ambiguous citations containing two URLs. [Public R311 round record](../../research/autoresearch/rounds/00311.md)

## Matched Hebbian checks after the repairs, 5 December 2026

Each pair used seed 1, a common reserved development split and a 49-call ceiling. The R308 child changed the failing sampler in the frozen candidate. The linear-head child ran from the frozen CPU-control feature against the same R81 parent.

| Candidate | Task | R81 recovery | Candidate recovery | Calls (R81 / candidate) |
|---|---|---:|---:|---:|
| Repaired R308 | task-21 | 0.0000% | 0.0000% | 49 / 49 |
| Repaired R308 | task-31 | 0.0000% | 0.0000% | 48 / 49 |
| Linear-head repair | task-05 | 29.5323% | 29.5323% | 48 / 48 |

The evaluator authenticated the R308 proposal at its charged forward pass on both tasks. Both proposals lost during search or final confirmation. The task-05 feature abstained because its two development subsets did not agree on an improving swap. All three paired recovery deltas were zero. The signed 42-task reference for these debugging runs is R81 at 10.5362% mean recovery and 2/84 solved trials.

## R318 development scratch failure

The first causal exception on task 14, seed 1, was `OSError: Not enough free space to write 134217728 bytes`. On task 31, seed 1, it was `OSError: [Errno 28] No space left on device`. Both came from the forward client writing NumPy activations during R81’s dense repair. The surrounding JSON decoding and subprocess errors followed those writes. The evaluator now places its temporary files in private, configurable scratch and records recognized out-of-space messages on failed trials. [Historical decision](../../research/autoresearch/rounds/00318.md)

Retrying just those two cases completed all 42 seed-1 development pairs for the frozen R318 archive. The original 40 measurements were preserved. Each retried case used 49 calls and tied R81. R318 averaged **11.6762%** versus **11.7479%** for R81, a difference of **−0.0716 pp**. Each solved **1/42** development cases. A separate frozen R81 control on task 05, seed 1, returned a byte-identical development record and identical 48 charged requests on the new scratch volume.

## R322 specialist abstention and forced development check

On task 30, seed 1, R322 selected row 150, columns 512 and 698, of the ELECTRA layer-1 output projection and charged one activation read. The measured slope was −0.0261 (accepted range 0.5 to 2.0). Its cancellation fraction was 1.0296 (maximum 0.25). The code returned `no_common_direction_cancellation` before constructing or screening an edit. The remaining calls went to R81. Those events belong to the separate specialist check. [Historical decision](../../research/autoresearch/rounds/00322.md)

A frozen diagnostic forced one half-attenuation of those two coefficients along their weight-implied direction, using the same reserved inputs, seed and 49-call ceiling. The evaluator verified the scored edit hash `138b24097c31f0fe17f8954e852baba9405cc5b395297555631daee5da501c61`. Its first screen gave a paired native gain of **0.000645** with **SE 0.003383**. A different repair superseded the two coefficients before final confirmation. End-to-end development recovery was **14.1770%** in the forced arm versus **16.4155%** for both natural routing and R81. This is evidence for keeping the abstention on this case. Future targeted author feedback includes the recognized guard and screening decision alongside the scored-proposal flag.

On a prepared runner with the original R322 archive, `check_r322_diagnostic.py` reproduces the natural and forced branches on synthetic inputs. With the service paused, `r322_diagnostic.py <diagnostic-directory>` replays the matched development check.

## Publisher retry

`check_publish_retry.py` runs the normal publisher against a disposable local Git remote. It removes an ordinary round page, exercises both a missing working-copy file and a missing committed page, then changes only the candidate manifest with every score fixed. The retry restores the page, updates the digest in the ledger and report, and makes no further commit on a clean repeat.

## Quadratic screen winner

With twelve scored points, the earlier quadratic child nominated a raw gain of 0.19965 with SE 0.12. R81’s uncertainty guard rejected it. Version 2 checks the already-scored points against that same guard using the final query count. It selected the admissible 0.18717 with SE 0.00010 with identical forward requests and the same reserved confirmation. Rechecking the historical EnCodec, damaged and intact DeBERTa, and low-budget traces produced the same four decisions. Both EnCodec arms had passed confirmation. [Pilot results](README.md#native-hints-and-the-r81-quadratic-study)
