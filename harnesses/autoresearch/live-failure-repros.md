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
