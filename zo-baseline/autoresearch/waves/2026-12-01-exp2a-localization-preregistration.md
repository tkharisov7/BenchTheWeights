# Experiment 2A Preregistration — Reference-Free Dispersion-Contrast MAD Fault Localization

- **Date:** 2026-12-01
- **Track:** `Structure-informed ZO` (ablation directly paired against `Scalar-only ZO` Fixed-step STP `exp1-fixed-stp.pyz`, and compared cross-track against frozen `Moment + margin`, 49-call `head-poem-v2`, and `hybrid-v2`)
- **Literature basis:** RepTran ([`arXiv:2607.11193`](https://arxiv.org/abs/2607.11193), v2 2026-07-14), BitFlipScope ([`arXiv:2512.22174`](https://arxiv.org/abs/2512.22174), v2 2026-04-14 / IEEE HOST 2026), VLM Weight-Space Repair ([`arXiv:2611.23615`](https://arxiv.org/abs/2611.23615), v2 2026-11-19). See `jobs/zo-autoresearch/2026-12-01-literature-queue.md`.

---

## 1. Hypothesis & Controlled Single-Factor Ablation

- **Hypothesis:** Replacing shape-and-seed random block selection with **3-call reference-free Dispersion-Contrast MAD fault localization**—while holding the **Fixed-step STP update rule**, **$d \le 8$ multiplicative coordinate adapter**, **3% (or tighter) edit cap**, **seeded split**, **locked $2\cdot\text{SE}$ confirmation judge**, and **49-call total budget** strictly fixed—increases paired normalized development gain across tasks and architecture families relative to `exp1-fixed-stp.pyz`.
- **Parent / Within-Update-Rule Comparator:**
  - `candidates/exp1-fixed-stp.pyz` (`85990be1e866f7707f7e54138dab5ab371275cb6d95e59b8925cce5a81e629c4`, Scalar-only ZO, Fixed-step STP on random shape-and-seed blocks: 1.82% mean on 7-task seed-1 pilot).
- **Frozen Challenger Archive (Built Before Any Pilot Execution):**
  - `candidates/exp2a-disp-loc-stp.pyz` (`98d6821e47ee9d50ad8022a2a8fca550112ea15578585bee91624c8020a4a1dc`)
- **Preserved Structure-Informed Controls (Read-Only):**
  - `baselines/zo/moment-zo.pyz` (`47bb28e5e6175480cc89a7f1aaf809f8fd5b1421613e41d919c4c48d7455bca8`)
  - `head-poem-v2` (49-call control, `db2dd64b...`) & `hybrid-v2` (49-call control, `db2dd64b...`), keeping CIFAR-10 (`task-05`) and CIFAR-100 (`task-06`) explicitly visible.

---

## 2. Disclosed Signals Used & Novelty vs. Existing Baselines

- **Signals used (all charged inside the 49-call budget):**
  1. Per-example native scores on a small `fit` subset (`fit_sub`) from **1** charged `evaluate(model="original")` call (never touches `screen` or `check`).
  2. Per-channel activation means and variances (`:in:mean`, `:in:var`, `:out:mean`, `:out:var`) across all parameterized `Conv*`, `Linear`, `Conv1D`, and `Norm/Scale` modules from **2** charged `read(model="original", reduce="channel_stats", module_inputs=True, outputs=False)` calls on high- vs. low-scoring `fit_sub` halves (or split halves when all scores tie).
  3. Damaged checkpoint weights (`api.original`) strictly for the multiplicative adapter $(1 + x_j) w_j^{(0)}$ (zero low-bit/mantissa inspection).
- **Signals NOT used:** BatchNorm `running_mean`/`running_var` buffers (orthogonal to `moment_repair.py`/`structural.py`), SVD/weight-spectrum outlier scores (distinct from discarded spectral experiment), residual-stream alignment or hard-zero bypasses (distinct from discarded residual-alignment and `adaptive.py`'s `residual_groups`), raw labels/head refitting, backpropagation/autograd, reference weights.
- **Precision-invariance control (VLM repair study `2611.23615`):** Verified via deterministic unit test that rounding damaged weights to BF16 yields the same top localized blocks.

---

## 3. Exact Localization Formula & 8-Block Allocation

Let `n_diag = 8` for `asr`/`audio_reconstruction`, `16` for `segmentation`/`depth`/`reconstruction`/`denoising`, and `32` otherwise; `fit_sub = spread(fit, n_diag)`.

1. **Good-vs-bad partition (Call 1):** Evaluate `fit_sub`; read `original_per_example_score`. If `max - min > 1e-12`, split into lowest-scoring half $\mathcal{I}_b$ and highest-scoring half $\mathcal{I}_g$ (`has_contrast = True`); else alternating split halves (`has_contrast = False`).
2. **Channel-stats reads (Calls 2–3):** Hook all parameterized `Conv*`, `Linear`, `Conv1D`, and `Norm/Scale` modules (mapping `weight_norm` layers to `.parametrizations.weight.original0` axis 0; `Conv1D`/`ConvTranspose*` to `.weight` axis 1; others to `.weight` axis 0; shape-verified `shape[axis] == C_out`).
3. **Per-channel & per-module scores (0 extra calls):**
   - Channel std & RMS on $s \in \{g, b\}$: $\sigma_c^{(s)} = \sqrt{\max(\text{var}_c^{(s)}, 0) + 10^{-6}}$, $e_c^{(s)} = \sqrt{(\mu_c^{(s)})^2 + \max(\text{var}_c^{(s)}, 0) + 10^{-6}}$.
   - Replicated within-layer channel log-RMS deviation (natural-log units, preventing self-deflation when 10–35% of channels are corrupted):
     $$a_c = \min\!\big(|\log e_c^{(g)} - \operatorname{median}(\log e^{(g)})|,\; |\log e_c^{(b)} - \operatorname{median}(\log e^{(b)})|\big).$$
   - RepTran-adapted forward good-vs-bad contrast (`has_contrast=True`, clipped at 10.0; else 0):
     $$d_c = \operatorname{clip}\!\left(\left|\log\frac{\sigma_c^{(b)}}{\sigma_c^{(g)}}\right| + 0.5\frac{|\mu_c^{(b)} - \mu_c^{(g)}|}{\sqrt{\frac{1}{2}((\sigma_c^{(g)})^2 + (\sigma_c^{(b)})^2)} + 10^{-5}},\; 0,\; 10\right).$$
   - Channel rank score: $s_c = a_c + d_c$.
   - Peer-grouped (within `"conv"`, `"linear"`, `"norm"` groups of size $\ge 3$, else global) Median/MAD z-scores (BitFlipScope Appendix C):
     - $z_{\text{gain}}(m)$: two-sided MAD z-score (scale floor `0.25`) of $g_m = \log\frac{\operatorname{median}(e_{\text{out}}) + 10^{-5}}{\operatorname{median}(e_{\text{in}}) + 10^{-5}}$ when `:in` is available (0 otherwise).
     - $z_{\text{disp}}(m)$: positive MAD z-score (scale floor `0.25`) of $\operatorname{quantile}_{0.90}(a_c)$.
     - $z_{\text{contrast}}(m)$: positive MAD z-score (scale floor `0.15`) of $\operatorname{quantile}_{0.90}(d_c)$.
   - Module rank score: $\text{ModScore}(m) = z_{\text{gain}}(m) + z_{\text{disp}}(m) + z_{\text{contrast}}(m)$.
4. **Disjoint 8-block selection (`d <= 8`, combined size $\le \text{limit}$):**
   - Traverse modules in descending `ModScore(m)` order with dynamic priority share `cap = min(remaining_budget, max(remaining_budget // slots_left, int(remaining_budget * 0.45)))` (final slot uses `remaining_budget`). For each of the top-2 modules that exhibit strong channel outliers (`C_out >= 8`, at least one channel with $a_c \ge \max(0.85, 2 \cdot \operatorname{median}(a_c))$, and $\ge 2$ slots left), emit **2 disjoint channel-aligned blocks**: (i) top outlier channels (bounded to $\le \min(\text{max\_ch}, C_{\text{out}}-2)$ by $s_c$), and (ii) top remaining complement channels (up to `cap2`). For subsequent ranked modules, emit **1 block** (whole tensor if it fits in `cap`, else top `max_ch` channels by $s_c$).
   - If fewer than 8 blocks are filled, pad remaining disjoint slots with the Experiment 1 shape-and-seed fallback.

---

## 4. Exact 49-Call Forward Accounting (Fixed Update Rule)

| Budget Component | `exp1-fixed-stp.pyz` (Random Support) | `exp2a-disp-loc-stp.pyz` (Localized Support) |
|---|---:|---:|
| Diagnostic calls on `fit_sub` (`1 evaluate + 2 read`) | 0 | **3** |
| Baseline (`model="original"` on `screen`) | 1 | **1** |
| Fixed-step STP probes (`model="edited"` on `screen`, $\alpha=0.5, R=2.0$) | 23 pairs ($\le 46$) | **22 pairs ($\le 44$)** |
| Locked confirmation (`model="both"` on `check`, only if improved) | 0–1 | **0–1** |
| **Maximum total calls** | **48** | **49** |

---

## 5. Screening Plan, Promotion Bar & Fresh-Evaluation Gate

1. **Smoke test (`task-05`, seed 1):** Verify 0 rejected requests, $\le 49$ calls, edit cap compliance, and clean confirmation logging.
2. **Quick filter (7-task pilot, seed 1):** Compare `exp2a-disp-loc-stp.pyz` directly against `exp1-fixed-stp.pyz` (1.82%, 2/7 confirms) and the preserved controls (`moment` 12.21%, `head-poem-v2` 4.33%, `hybrid-v2` 4.96%).
3. **15-task, 14-family `development-v1` panel (`panel="development"`, manifest SHA-256 `963870b686a078c497f06393bd27d4997874ef0740e46786f21082f43b6efb24`):**
   - If `exp2a-disp-loc-stp.pyz` credibly improves over `exp1-fixed-stp.pyz` on the 7-task pilot, run BOTH `exp2a-disp-loc-stp.pyz` AND `exp1-fixed-stp.pyz` on the 15-task `development` panel (seed 1) alongside `moment` (`pilot-33rio884`), weighting all 14 families equally (`task-05` & `task-06` averaged within `resnet18`).
   - Run **seed 2** paired comparisons for surviving finalists and controls before freezing any challenger.
4. **Fresh held-out evaluation:** Remains **CLOSED** pending the explicit non-overlapping manifest and `evaluation/transfer.py` upgrade + control-reproduction gate.
