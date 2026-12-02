# BenchTheWeights zeroth-order autoresearch

This campaign records attempts to recover damaged model performance with one solver policy, up to 49 charged forward calls and no gradients. The signed result weights all 42 tasks equally and averages two solver seeds per task. Earlier waves document their original budgets separately.

- [Research waves, preregistrations and literature](waves/README.md)
- [Completed-round ledger](results.tsv)
- [Lessons from measured attempts](lessons.md)
- [Frozen baseline source and executable](checkpoints/baseline)
- [Per-round reports](rounds)

The snapshot contains **77 completed automated rounds** and **17 frozen automated candidate checkpoints**, plus the baseline and four standalone control archives. The signed incumbent is **Moment + margin, 7.44% mean recovery**. Snapshot time 2026-12-02T17:20:50+01:00.

A quick result is a one-seed development screen. The broader development panel uses two seeds and 14 families. Fresh transfer measures independent corruptions with intact controls. The signed columns are blank until evaluation on all 42 tasks. Deltas are in percentage points. Each round has a separate commit, with tags for selected source checkpoints.

To verify a published solver, run `sha256sum -c SHA256SUMS` from its checkpoint directory. `source/` contains the Python files in that zipapp. Benchmarks require the project evaluation environment and the pinned benchmark assets. The ledger records original capsule commit IDs for local provenance and SHA-256 digests for published binaries.

Rounds awaiting a decision at the snapshot are round-00068, round-00069, round-00070, round-00071, round-00072, round-00083. Private evaluator artifacts stay in the evaluation environment.
