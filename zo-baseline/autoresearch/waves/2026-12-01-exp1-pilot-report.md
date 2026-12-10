# Experiment 1 Development Pilot Report — 2026-12-01

- **Preregistration:** `jobs/zo-autoresearch/2026-12-01-exp1-preregistration.md`
- **Append-only ledger:** `jobs/zo-autoresearch/results.tsv`
- **Panel:** 7-task development-only CUDA pilot (`task-05, task-06, task-10, task-12, task-21, task-35, task-38`), solver seed `1`, 49-call hard ceiling, 3% edit cap, locked $2\cdot\text{SE}$ confirmation judge.
- **Fresh held-out evaluation:** **CLOSED** (pending family-balanced selection, `baselines/zo/evaluation/transfer.py` archive/manifest upgrade + reproduction check, and overlap-audited manifest).

---

## 1. Archive Integrity Verification

All incumbent and control archives in `baselines/zo/` remain byte-identical to their frozen SHA-256 digests:

| Archive | Role | Verified SHA-256 |
|---|---|---|
| `baselines/zo/moment-zo.pyz` | Frozen all-task incumbent (`moment`) | `47bb28e5e6175480cc89a7f1aaf809f8fd5b1421613e41d919c4c48d7455bca8` |
| `baselines/zo/benchtheweights-zo.pyz` | Preserved controls (`head-poem-v2`, `hybrid-v2`) | `db2dd64bd22c86f1f7ab235cbf39f4e194c7d74b5e76943f049cecd892af6b59` |
| `baselines/zo/adaptive-zo.pyz` | Frozen earlier control (`adaptive`) | `6c2a0f2192015175a26c6f3895c16e3e87aaa87d1a3677d4b61b5a3c36f32f4e` |
| `candidates/exp1-fixed-stp.pyz` | Exp 1 Arm A (`Scalar-only ZO`: Fixed-step STP) | `85990be1e866f7707f7e54138dab5ab371275cb6d95e59b8925cce5a81e629c4` |
| `candidates/exp1-adaptive-stp.pyz` | Exp 1 Arm B (`Scalar-only ZO`: Success-adaptive STP) | `b33f73071346625d501132430a4a9c9c3918078e37a2c23678eb2ce3ed312543` |
| `candidates/exp1-poem.pyz` | Exp 1 Arm C (`Scalar-only ZO`: POEM ICML 2025 Alg. 1) | `c2e6c2deae42f5b64c5abe9ab722251aea07a720e930d8b71a802924b4a3e736` |

---

## 2. Summary Across Scalar-Only Arms and Preserved Controls (Seed 1, 49-Call Pilot)

Pilot metric: mean over the 7 tasks of `accepted_native_gain / public_score_gap` (abstention or failed locked confirmation = `0.00%`). Coarse-metric confirmations = `0` across all six runs below. All runs returned `exit_code: 0` with `0` rejected requests and respected the 49-call ceiling.

| Run ID | Method / Arm | Track | Mean Normalized Locked Gain | Locked Accepts | Task 05 (CIFAR-10) | Task 06 (CIFAR-100) | Max / Mean Passes | Disposition |
|---|---|---|---:|---:|---:|---:|---:|---|
| `pilot-_kc4qkcn` | **Moment + margin** (control) | Structure-informed ZO | **12.21%** | 6/7 | **24.45%** (48p) | 8.23% (49p) | 49 / 40.29 | `keep` (incumbent) |
| `pilot-krvawqpz` | **Head repair + proj. POEM** (49-call control)\* | Structure-informed ZO | 4.33% | 2/7 | 24.11% (49p) | 6.22% (49p) | 49 / 30.00 | `keep` (control) |
| `pilot-uar39nbt` | **Structural + head hybrid** (49-call control)\* | Structure-informed ZO | 4.96% | 2/7 | 24.11% (43p) | **10.61%** (47p) | 47 / 28.86 | `keep` (control) |
| `pilot-n7vbw0ss` | **Arm A: Fixed-step STP** (`exp1-fixed-stp.pyz`) | Scalar-only ZO | **1.82%** | 2/7 | 0.00% (48p, rej) | 0.00% (48p, rej) | 48 / 47.86 | `keep` (track baseline) |
| `pilot-rsc750v2` | **Arm B: Success-adaptive STP** (`exp1-adaptive-stp.pyz`) | Scalar-only ZO | 1.22% | 2/7 | 0.00% (48p, rej) | 0.00% (48p, rej) | 48 / 47.86 | `discard` vs Arm A |
| `pilot-vmw7tx_0` | **Arm C: POEM** (`exp1-poem.pyz`) | Scalar-only ZO | 1.28% | **3/7** | 0.00% (49p, rej) | 0.00% (49p, rej) | 49 / 48.71 | `inconclusive` vs Arm A |

\* *Note on preserved V2 controls:* On non-classifier `task-10`, `head-poem-v2` and `hybrid-v2` fall back to V2's multi-pass controller (46 passes, 6,918 edited params) without emitting a `locked_confirmation` record. The locked-confirmation summary assigns that case zero credit. Its total development gain under the same single locked judge is unmeasured. Historical 42-task 2-seed hidden recovery from `jobs/zo-adaptive/by-task.csv` (where `head-poem-v2` reached 50 calls): `moment` 7.44% (task-05 26.81%, task-06 9.96%, task-10 5.67%), `head-poem-v2` 2.68% (task-05 26.93%, task-06 8.90%, task-10 6.34%), `hybrid-v2` 3.09% (task-05 25.94%, task-06 12.94%, task-10 6.34%).

Additional smoke runs logged in `results.tsv`:
- `pilot-35sszojs`: `moment` on `task-05` — accepted `+0.202857 ± 0.030361` (24.45% of gap), 48 passes, 5,130 edits.
- `pilot-dgpokpsv`: `exp1-fixed-stp.pyz` on `task-05` — rejected `-0.020000 ± 0.024756`, 48 passes, 0 edits (reproduced bit-for-bit in `pilot-n7vbw0ss`).

---

## 3. Per-Task Breakdown Across the Three Scalar-Only Arms (Identical Supports & Directions)

Entries show `confirmed_gain / gap` (or raw confirmation `diff ± se` when rejected by the locked $2\cdot\text{SE}$ judge; `abstain` when no screened proposal beat baseline).

| Task | Model | Public Gap | Moment + Margin (Control) | Arm A: Fixed STP | Arm B: Adaptive STP | Arm C: POEM |
|---|---|---:|---|---|---|---|
| `task-05` | ResNet-18 CIFAR-10 | 0.8296 | **+0.202857** (24.45%, acc, 48p) | rej `-0.0200 ± 0.0248` (48p) | rej `-0.0200 ± 0.0248` (48p) | rej `-0.0200 ± 0.0248` (49p) |
| `task-06` | ResNet-18 CIFAR-100 | 0.7808 | **+0.064286** (8.23%, acc, 49p) | rej `+0.0000 ± 0.0000` (48p) | rej `+0.0000 ± 0.0029` (48p) | rej `+0.0000 ± 0.0050` (49p) |
| `task-10` | TinyStories-33M (LM) | 5.0363 | **+0.287141** (5.70%, acc, 34p) | **+0.250696** (4.98%, acc, 48p) | **+0.234259** (4.65%, acc, 48p) | **+0.204520** (4.06%, acc, 49p) |
| `task-12` | BERT-tiny (MLM) | 0.2394 | **+0.022204** (9.27%, acc, 31p) | **+0.018640** (7.79%, acc, 48p) | **+0.009320** (3.89%, acc, 48p) | **+0.006031** (2.52%, acc, 49p) |
| `task-21` | TinyCLIP (ImageNetV2) | 0.3628 | rej `-0.0029 ± 0.0029` (46p) | abstain (47p) | abstain (47p) | abstain (47p) |
| `task-35` | ChemBERTa-77M (MLM) | 0.3214 | **+0.100181** (31.17%, acc, 41p) | rej `+0.0117 ± 0.0063` (48p) | rej `+0.0018 ± 0.0046` (48p) | rej `-0.0090 ± 0.0074` (49p) |
| `task-38` | DistilGPT-2 (LAMBADA) | 0.2298 | **+0.015233** (6.63%, acc, 33p) | rej `+0.0025 ± 0.0020` (48p) | rej `+0.0031 ± 0.0021` (48p) | **+0.005520** (2.40%, acc, 49p) |

---

## 4. Scientific Takeaways & Next Steps

1. **Scalar-only ZO achieves real, locked-confirmed recovery without structural signals:** Purely from scalar development scores on 8 randomly selected shape-and-seed parameter blocks, scalar-only ZO achieved locked confirmations on **2/7 tasks (Fixed/Adaptive STP)** and **3/7 tasks (POEM)**—reaching 4.98% on `task-10` (vs. 5.70% Moment + margin) and 7.79% on `task-12` (vs. 9.27% Moment + margin), with zero measured confirmation regressions installed (all weak/noisy candidates cleanly rejected and reverted to 0 edits).
2. **Adaptive step sizes did NOT beat Fixed-step STP on mean pilot gain in 23 iterations:**
   - **Arm A (Fixed-step STP, 1.82%)** achieved the highest mean normalized pilot gain across the 7 tasks, beating both **Arm B (Adaptive STP, 1.22%)** and **Arm C (POEM, 1.28%)** on both `task-10` and `task-12`.
   - **Possible mechanism worth testing:** Halving the radius on every non-improving random direction rapidly shrinks the step size in $d=8$ (where a random direction has high probability of not improving on a single step), throttling movement before a good direction is encountered.
   - **Why POEM showed a mixed tradeoff (3/7 confirms, 1.28% mean):** The POEM-style arm produced the only scalar-only confirmation on task 38 (+2.40%, $2.98\times\text{SE}$). Fixed-step STP confirmed larger gains on tasks 10 and 12 within the same forward budget.
3. **Discrete classification & support bottleneck (CIFAR `task-05`, `task-06`, TinyCLIP `task-21`):**
   - On task 05, the fixed and POEM-style arms nominated their step 2 negative probe and the adaptive arm nominated its step 1 positive probe. All three had the same confirmation result (`−0.0200 ± 0.0248`) and restored the received weights.
   - On `task-06`, all three arms yielded near-zero confirmation deltas (`0.0000`, rejected), while `hybrid-v2` (10.61%) and `moment` (8.23%) recovered strongly using head/structural localization.
   - On `task-21`, all three arms abstained at 47 passes (no candidate beat baseline on `screen`).
   - The three-arm comparison isolates the update rule conditional on the shared random support, up to POEM's additional screened call. Moment + margin also changes the proposal types and information available to the solver. Its larger gain motivates a paired localization ablation with the update rule and budget fixed.
4. **Next research round.** Hold the update rule fixed and test an evidence-based fault-localization candidate on the seven-task panel. The broader 15-task development panel uses equal family weights. Repeat seed 2 for finalists and controls. Adapt optimizer rules and geometry in separate comparisons. Fresh evaluation requires a supported case manifest, an existing-control reproduction check, and disjoint example IDs. Ongoing research loop · [Development panel](development-panel.json)
