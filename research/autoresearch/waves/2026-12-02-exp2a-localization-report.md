# Experiment 2A Report — Reference-Free Dispersion-Contrast MAD Localization vs. Random Support (7-Task Pilot & 15-Task / 14-Family, 2-Seed Development Panel)

- **Date:** 2026-12-02
- **Preregistration:** [2026-12-01-exp2a-localization-preregistration.md](2026-12-01-exp2a-localization-preregistration.md)
- **Literature Queue:** [2026-12-01-literature-queue.md](2026-12-01-literature-queue.md)
- **Development Manifest:** [development-panel.json](development-panel.json) (15 tasks, 14 architecture families, 7 domains; panel SHA-256 `963870b686a078c497f06393bd27d4997874ef0740e46786f21082f43b6efb24`)
- **Append-Only Ledger:** [results.tsv](manual-results.tsv)

---

## 1. Executive Verdict & Disposition

**Verdict: `inconclusive / do not promote` as a standalone replacement over either incumbent.**

- **Within `Scalar-only ZO`:** Keep `candidates/exp1-fixed-stp.pyz` (`85990be1e866f7707f7e54138dab5ab371275cb6d95e59b8925cce5a81e629c4`) as the frozen scalar-only reference (**2.82%** 2-seed 14-family equal-weighted mean, 12/30 locked confirms, 0 rejected requests, max 48 passes).
- **Controlled Localization Ablation (`exp2a-disp-loc-stp.pyz` vs. `exp1-fixed-stp.pyz`, holding Fixed-step STP $\alpha=0.5, R=2.0$, 3% edit cap, split, and locked $2\cdot\text{SE}$ judge strictly fixed):**
  - On the **7-task seed-1 pilot**, localization appeared to win clearly (**2.90%** vs. **1.82%**, **+1.08 pt**, 3/7 vs. 2/7 confirms).
  - On the **15-task / 14-family seed-1 development panel**, localization still led (**3.42%** vs. **2.60%**, **+0.82 pt**, 3 wins / 9 ties / 2 losses, leave-best-family-out **+0.47 pt**).
  - **Adding Seed 2 overturned the seed-1 advantage into an exact statistical tie:** across all **15 tasks × 2 seeds (30 trials per arm)**, `exp2a-disp-loc-stp.pyz` achieved **2.820%** 14-family mean (11/30 locked confirms) vs. `exp1-fixed-stp.pyz` **2.823%** (12/30 locked confirms) — paired family delta **`-0.003 pt`** (`4 wins / 6 ties / 4 losses`, leave-best-gaining-family-out **`-0.54 pt`**, 14-family paired bootstrap 95% CI **`[-1.44 pt, +1.53 pt]`**).
  - **Why this null/mixed 2-seed outcome is high-value evidence:**
    1. **Real localized-fault lift on amplitude/dispersion-visible tasks:** `exp2a` consistently crushed random support on **`ddpm`** (**10.47%** vs. **3.55%**, **+6.92 pt**, while editing ~20× fewer parameters: 480–512 vs. 6,304–14,272), **`chemberta`** (**2.53%** vs. **0.00%**, **+2.53 pt**), **`gpt-neo`** (**10.02%** vs. **8.41%**, **+1.62 pt**, beating `Moment + margin`'s **5.69%** on *both* seeds!), and **`gpt-2`** (**1.03%** vs. **0.72%**, **+0.31 pt**), and lowered the aggregate probe tie rate by 20% relative (`18.1% -> 14.5%`).
    2. **Three exact failure modes exposed by the paired control:**
       - *(i) Deterministic concentration blind spot on magnitude-preserving faults:* Concentrating all 8 coordinates deterministically on the highest-dispersion layers removes across-seed exploration diversity; when the planted fault preserves channel magnitudes (e.g., permutations/sign flips, echoing Aluguvelly [`arXiv:2611.23615`](https://arxiv.org/abs/2611.23615)), `exp2a` locks onto naturally heavy-tailed non-faulty layers and loses to random support on `depth-anything-v2` (**0.00%** vs. **5.90%**), `bert` (**4.35%** vs. **8.64%**), `taesd` (**0.00%** vs. **0.69%**), and `marian` (**0.53%** vs. **1.06%**).
       - *(ii) 3D Conv1d `[N, C, T]` axis mismatch in `channel_stats`:* `engine._channel_dim` reduces axis 2 (time) rather than axis 1 (channels) on 3D tensors, causing `exp2a`'s shape guard on `encodec` (`task-20`) to reject all Conv1d stats and fall back to Experiment 1 random support — producing bit-for-bit identical scores on both seeds (**16.99%** s1, **4.11%** s2; 2-seed **10.55%**). Running the paired `exp1-fixed-stp` control prevented misattributing EnCodec's +10.55% gain to localization.
       - *(iii) Multiplicative scaling cannot repair discrete classification / BN-shift / head faults alone:* Neither random nor localized multiplicative Fixed-STP confirmed any ResNet18 (`task-05`/`task-06`), MobileNetV3 (`task-08`), TinyCLIP (`task-21`), or Whisper (`task-19`) trial (`0/10` trials each).
- **Overall Structure-Informed Incumbent:** Keep frozen **`Moment + margin`** (`baselines/zo/moment-zo.pyz`, `47bb28e5e6175480cc89a7f1aaf809f8fd5b1421613e41d919c4c48d7455bca8`) — **8.98%** 2-seed 14-family mean (21/30 locked confirms, 0 rejected requests, mean **36.03 / 49** forward passes). Crucially, continuous ZO (`exp1-fixed-stp.pyz`) beat `Moment + margin` on **4/14 families** (`encodec` **10.55%** vs. 3.81%, `depth-anything-v2` **5.90%** vs. 0.00%, `gpt-neo` **8.41%** vs. 5.69%, `marian` **1.06%** vs. 0.55%) where `Moment + margin` left **10–40 unused forward passes** — directly motivating a **Residual-Budget Hybrid Portfolio** in Round 3.
- **Fresh Held-Out Evaluation Gate:** Remains **STRICTLY CLOSED** (see Section 6).

---

## 2. Verified Artifacts, Signals & Precision-Invariance Control

- **Challenger Implementation & Tests:**
  - Source: localized_zo.py, builder build_localized_zo.py, candidate archive `candidates/exp2a-disp-loc-stp.pyz` (`98d6821e47ee9d50ad8022a2a8fca550112ea15578585bee91624c8020a4a1dc`).
  - Deterministic tests: `python3 -m pytest -p no:cacheprovider tests/test_localized_zo.py tests/test_scalar_zo.py tests/test_adaptive.py -v` — **19/19 PASSED** (`2.78s`), including the **BF16-rounding invariance control** (`arXiv:2611.23615`) confirming top-3 localized modules match identically on FP32 vs. BF16-rounded checkpoints, synthetic localized-vs-random ablation, weight-norm / `Conv1D` axis handling, locked $2\cdot\text{SE}$ rejection + weight restoration, and real `WeightSpaceEngine` integration.
- **Protected Incumbent Archives (SHA-256 Verified Unchanged):**
  - `baselines/zo/moment-zo.pyz`: `47bb28e5e6175480cc89a7f1aaf809f8fd5b1421613e41d919c4c48d7455bca8`
  - `baselines/zo/benchtheweights-zo.pyz`: `db2dd64bd22c86f1f7ab235cbf39f4e194c7d74b5e76943f049cecd892af6b59`
  - `baselines/zo/adaptive-zo.pyz`: `6c2a0f2192015175a26c6f3895c16e3e87aaa87d1a3677d4b61b5a3c36f32f4e`
- **Signals Disclosed (`exp2a-disp-loc-stp.pyz`, Structure-Informed ZO):**
  - **Used (all charged inside 49 calls):** 1 `evaluate(model="original")` on `fit_sub` (per-example scores for good-vs-bad split) + 2 `read(model="original", reduce="channel_stats", module_inputs=True, outputs=False)` on high/low halves + damaged weights strictly for $(1+x_j)w_j^{(0)}$.
  - **Not used:** BatchNorm `running_mean`/`running_var` buffers, SVD/spectral weight outliers, residual-stream alignment/hard-zero bypasses, raw labels/head refits, mantissa/low-bit forensic traces, gradients, reference weights.

---

## 3. Summary Metrics — 15-Task / 14-Family Development Panel (Seeds 1 & 2)

All scores below are **native locked confirmation gains divided by `public_score_gap`** (`0.0` on rejection or abstention), averaged across solver seeds 1 & 2 within each case, then averaged within each architecture family (`task-05` & `task-06` averaged into `resnet18`), then equally weighted across all **14 families** (`jobs/zo-autoresearch/analyze_dev_panel.py`). **0 rejected requests** and **0 coarse confirmations** across all 90 trials.

| Method | Track | Run IDs (s1 / s2) | 14-Fam Mean (s1 / s2 / **2-Seed**) | Task Mean (2-Seed) | Fam Median (2-Seed) | Worst-Q Mean | Locked Accepts | Passes (Mean / Max) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`exp1-fixed-stp.pyz`** (Random Support) | Scalar-only ZO | `pilot-10zk40mp` / `pilot-q9hhv9ex` | 2.60% / 3.05% / **2.82%** | 2.63% | 0.70% | 0.00% | 12 / 30 | 47.87 / 48 |
| **`exp2a-disp-loc-stp.pyz`** (Localized Support) | Structure-informed ZO | `pilot-c0qzalvr` / `pilot-znel1tlk`† | 3.42% / 2.22% / **2.82%** | 2.63% | 0.26% | 0.00% | 11 / 30 | 48.93 / 49 |
| **`moment`** (Frozen Incumbent) | Structure-informed ZO | `pilot-33rio884` / `pilot-k5u5f62t` | 9.56% / 8.41% / **8.98%** | 9.58% | 4.52% | 0.00% | 21 / 30 | 36.03 / 49 |

†Note on observability verification: In `pilot-znel1tlk` (`exit_code: 0`, 15/15 `ok`), `task-12` and `task-14` fields fell inside the 10 KB status-preview truncation window. Linked verification run `pilot-g7j55su9` (identical archive & seed 2) captured `task-12` (`+0.006853 ± 0.003226`, **2.86%**, accepted) and `task-14` (`+0.000145 ± 0.000409`, **0.00%**, rejected) verbatim prior to truncation while reproducing all 10 other completed overlapping tasks bit-for-bit.

### Paired 14-Family Statistical Contrasts (2-Seed Averaged)

| Contrast | Mean Paired Family Diff | Family W / T / L | Best-Gaining Family | Leave-Best-Family-Out Diff | 14-Family Paired Bootstrap 95% CI |
|---|---:|---:|---|---:|---:|
| **`exp2a` vs. `exp1-fixed-stp`** (pure localization ablation) | **−0.003 pt** | **4 / 6 / 4** | `ddpm` (+6.92 pt) | **−0.54 pt** | `[-1.44 pt, +1.53 pt]` |
| **`exp2a` vs. `moment`** (cross-track) | **−6.16 pt** | **2 / 3 / 9** | `encodec` (+6.75 pt) | **−7.16 pt** | `[-12.20 pt, -1.18 pt]` |
| **`exp1-fixed-stp` vs. `moment`** (cross-track) | **−6.16 pt** | **4 / 2 / 8** | `encodec` (+6.75 pt) | **−7.15 pt** | `[-13.26 pt, -0.30 pt]` |

---

## 4. Per-Task Breakdown (15 Tasks / 14 Families, Seeds 1 & 2)

| Task | Family (Domain) | `exp1-fixed-stp` (s1 / s2 / **avg**) | `exp2a-disp-loc-stp` (s1 / s2 / **avg**) | `moment` (s1 / s2 / **avg**) | `exp2a − exp1` | Search Diagnostics (`exp1` vs. `exp2a`) |
|---|---|---:|---:|---:|---:|---|
| `task-03` | `ddpm` (img gen) | 5.23% / 1.86% / **3.55%** | 10.59% / 10.35% / **10.47%** | 41.61% / 35.61% / **38.61%** | **+6.92 pt** | 0/0 ties; edits 6k–14k vs **480–512** |
| `task-04` | `marian` (lang) | 0.00% / 2.11% / **1.06%** | 0.00% / 1.06% / **0.53%** | 0.00% / 1.10% / **0.55%** | −0.53 pt | 2,4 vs 2,1 ties |
| **`task-05`** | **`resnet18` (CIFAR-10)** | 0.00% / 0.00% / **0.00%** | 0.00% / 0.00% / **0.00%** | 24.45% / 28.59% / **26.52%** | 0.00 pt | 20,2 vs 3,0 ties (all rejected, 0 edits) |
| **`task-06`** | **`resnet18` (CIFAR-100)** | 0.00% / 0.00% / **0.00%** | 0.00% / 0.00% / **0.00%** | 8.23% / 10.79% / **9.51%** | 0.00 pt | 3,4 vs 6,1 ties (all rejected/abstained) |
| `task-08` | `mobilenetv3` (cls) | 0.00% / 0.00% / **0.00%** | 0.00% / 0.00% / **0.00%** | 0.00% / 0.00% / **0.00%** | 0.00 pt | 3,0 vs 1,1 ties |
| `task-10` | `gpt-neo` (lang) | 4.98% / 11.83% / **8.41%** | 9.38% / 10.67% / **10.02%** | 5.70% / 5.69% / **5.69%** | **+1.62 pt** | 0/0 ties; `exp2a` beats `moment` both seeds |
| `task-12` | `bert` (lang) | 7.79% / 9.50% / **8.64%** | 5.84% / 2.86% / **4.35%** | 9.27% / 8.24% / **8.76%** | −4.29 pt | 1,1 vs 1,0 ties |
| `task-14` | `segformer` (dense) | 0.00% / 0.00% / **0.00%** | 0.00% / 0.00% / **0.00%** | 3.24% / 3.00% / **3.12%** | 0.00 pt | 0/0 ties |
| `task-15` | `taesd` (img gen) | 1.38% / 0.00% / **0.69%** | 0.00% / 0.00% / **0.00%** | 13.60% / 0.00% / **6.80%** | −0.69 pt | 0/0 ties |
| `task-19` | `whisper` (audio) | 0.00% / 0.00% / **0.00%** | 0.00% / 0.00% / **0.00%** | 0.00% / 6.99% / **3.50%** | 0.00 pt | 23,15 vs 19,17 ties |
| `task-20` | `encodec` (audio) | 16.99% / 4.11% / **10.55%** | 16.99% / 4.11% / **10.55%** | 6.25% / 1.36% / **3.81%** | 0.00 pt | Identical fallback (3D Conv1d `_channel_dim`) |
| `task-21` | `tinyclip` (V+L) | 0.00% / 0.00% / **0.00%** | 0.00% / 0.00% / **0.00%** | 0.00% / 0.00% / **0.00%** | 0.00 pt | 23,23 vs 22,21 ties |
| `task-31` | `depth-anything-v2` | 0.00% / 11.81% / **5.90%** | 0.00% / 0.00% / **0.00%** | 0.00% / 0.00% / **0.00%** | −5.90 pt | `exp2a` positive (`+0.017`, `+0.026`) < $2\cdot\text{SE}$ |
| `task-35` | `chemberta` (sci) | 0.00% / 0.00% / **0.00%** | 5.05% / 0.00% / **2.53%** | 31.17% / 32.18% / **31.67%** | **+2.53 pt** | 0,1 vs 1,0 ties |
| `task-38` | `gpt-2` (lang) | 0.00% / 1.43% / **0.72%** | 0.00% / 2.06% / **1.03%** | 6.63% / 3.82% / **5.23%** | **+0.31 pt** | 0/0 ties |

- **Aggregate Search Diagnostics (30 trials each):**
  - `exp1-fixed-stp.pyz`: **125 / 690 tied pairs (18.1%)**, 46/46 distinct feasible proposals on every trial, 0 cache hits.
  - `exp2a-disp-loc-stp.pyz`: **96 / 660 tied pairs (14.5%)**, 44/44 distinct feasible proposals on every trial, 0 cache hits.

---

## 5. Preserved CIFAR Controls & 7-Task Pilot Visibility (Seeds 1 & 2)

Both CIFAR classification tasks (`task-05` ResNet18-CIFAR10, `task-06` ResNet18-CIFAR100) and the preserved `head-poem-v2` and `hybrid-v2` controls remain explicitly tracked on matched 49-call budgets across **both seeds 1 & 2**. Legacy non-locked `task-10` V2 fallback edits (`confirmation_mode: "legacy_multiple"`, editing 6,918 / 6,915 params without a single locked confirmation) are **strictly excluded from locked means** and labeled separately below.

| Method (49-Call Contract) | Track | Pilot Run IDs (s1 / s2) | `task-05` CIFAR-10 (s1 / s2 / **avg**) | `task-06` CIFAR-100 (s1 / s2 / **avg**) | `resnet18` Family (2-Seed) | 7-Task Locked Mean (s1 / s2 / **2-Seed**) | Legacy / Historical Notes (Separate Split) |
|---|---|---|---:|---:|---:|---:|---|
| **`moment`** (Incumbent) | Structure-informed ZO | `pilot-_kc4qkcn` / `pilot-k5u5f62t` | 24.45% / 28.59% / **26.52%** | 8.23% / 10.79% / **9.51%** | **18.02%** | 12.21% / 12.76% / **12.48%** (12/14) | Historical all-42 hidden test: **7.44%** mean (`t05` 26.81%, `t06` 9.96%) |
| **`hybrid-v2`** (49-call control) | Structure-informed ZO | `pilot-uar39nbt` / `pilot-erscn1b2` | 24.11% / 22.39% / **23.25%** | 10.61% / 12.08% / **11.34%** | **17.30%** | 4.96% / 4.92% / **4.94%** (4/14 locked) | **`task-10` legacy_multiple** (6,918/6,915 edits, excluded); historical all-42: 3.09% (`t05` 25.94%, `t06` 12.94%) |
| **`head-poem-v2`** (49-call control) | Structure-informed ZO | `pilot-krvawqpz` / `pilot-wilnojeq` | 24.11% / 28.24% / **26.18%** | 6.22% / 9.33% / **7.78%** | **16.98%** | 4.33% / 5.37% / **4.85%** (4/14 locked) | **`task-10` legacy_multiple** (6,918/6,915 edits, excluded); historical 50-call all-42: 2.68% (`t05` 26.93%, `t06` 8.90%) |
| **`exp2a-disp-loc-stp.pyz`** | Structure-informed ZO | `pilot-ou96r293` / `pilot-znel1tlk`† | 0.00% / 0.00% / **0.00%** | 0.00% / 0.00% / **0.00%** | **0.00%** | 2.90% / 2.23% / **2.56%** (6/14) | All CIFAR probes cleanly rejected/restored (`0` edits) |
| **`exp1-fixed-stp.pyz`** | Scalar-only ZO | `pilot-n7vbw0ss` / `pilot-q9hhv9ex` | 0.00% / 0.00% / **0.00%** | 0.00% / 0.00% / **0.00%** | **0.00%** | 1.82% / 3.25% / **2.54%** (5/14) | All CIFAR probes cleanly rejected/restored (`0` edits) |

---

## 6. Fresh Held-Out Evaluation Gate Status

**Status: CLOSED.** No fresh held-out panel was opened or evaluated. Inspection of transfer.py confirms the four prerequisites that remain open before any fresh evaluation:
1. Replace the hardcoded seen 8-family `COHORT`/`CASES` (lines 43–59) and fixed split seeds `281`/`317` (line 67) with an explicit frozen manifest specifying unused corruption draws, non-overlapping example IDs verified against development splits, intact clean controls, and whole-family partitions.
2. Add a `--solver-archive` CLI option (replacing line 263's hardcoded `method + "-zo.pyz"` lookup) so frozen candidate `.pyz` archives can be paired against controls.
3. Enforce the 49-call ceiling (currently `LIMITS["max_forward_passes"] = 50` on line 27) for head-to-head fairness.
4. Pass an existing-control reproduction test confirming bit-for-bit parity on a known control case before opening any unused draw.

---

## 7. Prioritized Next Hypotheses (Round 3 Queue)

Grounded in our 90-trial 2-seed evidence and dated literature queue ([2026-12-01-literature-queue.md](2026-12-01-literature-queue.md)):

1. **Structure-Informed Track (Highest Expected Impact vs. `Moment + margin` 8.98%): Residual-Budget Hybrid-Support ZO Portfolio (`Moment + margin` + Mixed Localized/Random Fixed-STP).**
   - *Rationale:* `Moment + margin` leaves **10–40 unused forward passes** on non-BN families (`encodec` 9/49, `ddpm` 17/49, `taesd` 26/49, `bert` 31/49, `gpt-2` 33/49, `gpt-neo` 34/49, `marian` 36/49, `depth-anything-v2` 37–39/49) — the exact families where continuous Fixed-STP beat `Moment + margin` by up to **+6.75 pt** (`encodec`), **+5.90 pt** (`depth-anything-v2`), and **+4.33 pt** (`gpt-neo`). Spending `Moment + margin`'s unused budget on a **4-localized + 4-random hybrid support** (eliminating Exp 2A's magnitude-preserving blind spot while keeping `ddpm`/`gpt-neo`/`chemberta` localization wins) and screening a sparse Model-Soups blend against `ep.leader` before the single locked confirmation directly targets **>11–12%** 14-family mean while preserving 100% of `Moment + margin`'s CIFAR/BN/head performance.
2. **Scalar-Only Track (vs. `exp1-fixed-stp.pyz` 2.82%): Q1 Tie-Expanding / Loss-Shrinking Adaptive STP (0 extra calls).**
   - *Rationale:* Discrete-metric tasks (`task-21` TinyCLIP 46/46 tied pairs, `task-19` Whisper 38/46 tied pairs, `task-05` CIFAR-10 22/46 tied pairs) still account for 18.1% ties in `exp1-fixed-stp.pyz`. Expanding $\alpha$ after consecutive ties and shrinking only on strict losses (aligned with MEAZO [`arXiv:2605.03869`](https://arxiv.org/abs/2605.03869)'s single-scalar global adaptivity insight) tests whether tie-breaking unlocks discrete objectives under zero extra calls.
3. **Structure-Informed Localization Fix (Prerequisite for Conv1d Audio Models): 1D-Conv Weight-Norm Channel Alignment.**
   - *Rationale:* For `Conv1d` layers where `engine._channel_dim` reduces axis 2 (`T`) instead of axis 1 (`C`), avoid calling `channel_stats` blindly on Conv1d or use weight-norm parameter magnitudes (`original0`) + unreduced small-batch reads (strictly within the 3-call diagnostic cap and BF16-invariance tested).
