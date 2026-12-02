# Experiment 1 Preregistration — Scalar-Only ZO Update Rules

- **Date:** 2026-12-01
- **Round directory:** `jobs/zo-autoresearch/`
- **Log file:** `jobs/zo-autoresearch/results.tsv` (append-only)
- **Track:** `Scalar-only ZO` (compared within-track against `Fixed-step STP`, and cross-track against frozen `Structure-informed ZO` controls)
- **Hypothesis:** On identical sparse parameter supports, probe directions, initial scale, screen examples, and projection under a 49-call budget, an adaptive step-size rule (**Success-adaptive STP** or **POEM**, Ren & Luo ICML 2025 Algorithm 1) improves native paired recovery relative to **Fixed-step STP**.

---

## 1. Frozen Parent & Control Archives (Read-Only, Protected)

| Role | Archive / Method | Track | SHA-256 | Historical 42-task (2 seeds) |
|---|---|---|---|---|
| Frozen all-task incumbent | `baselines/zo/moment-zo.pyz` (`moment`) | Structure-informed ZO | `47bb28e5e6175480cc89a7f1aaf809f8fd5b1421613e41d919c4c48d7455bca8` | 7.44% mean, 2.62% median; task-05 26.81%, task-06 9.96%; max 49 calls |
| Preserved CIFAR control 1 | `baselines/zo/benchtheweights-zo.pyz` (`head-poem-v2`) | Structure-informed ZO | `db2dd64bd22c86f1f7ab235cbf39f4e194c7d74b5e76943f049cecd892af6b59` | 2.68% mean; task-05 26.93%, task-06 8.90%; historical max 50 calls (re-run at 49 calls via `start_pilot`) |
| Preserved CIFAR control 2 | `baselines/zo/benchtheweights-zo.pyz` (`hybrid-v2`) | Structure-informed ZO | `db2dd64bd22c86f1f7ab235cbf39f4e194c7d74b5e76943f049cecd892af6b59` | 3.09% mean; task-05 25.94%, task-06 12.94%; max 48 calls |
| Frozen earlier baseline | `baselines/zo/adaptive-zo.pyz` (`adaptive`) | Structure-informed ZO | `6c2a0f2192015175a26c6f3895c16e3e87aaa87d1a3677d4b61b5a3c36f32f4e` | 7.05% mean, 2.33% median; task-05 27.19%, task-06 9.95%; max 45 calls |

All incumbent/control `.pyz` files are untouched. New candidate archives are built into `candidates/` only.

### Frozen Experiment 1 Candidate Archives (Built Before Pilot Execution)

| Arm | Candidate Archive | SHA-256 |
|---|---|---|
| Arm A — Fixed-step STP | `candidates/exp1-fixed-stp.pyz` | `85990be1e866f7707f7e54138dab5ab371275cb6d95e59b8925cce5a81e629c4` |
| Arm B — Success-adaptive STP | `candidates/exp1-adaptive-stp.pyz` | `b33f73071346625d501132430a4a9c9c3918078e37a2c23678eb2ce3ed312543` |
| Arm C — POEM (ICML 2025 Alg. 1) | `candidates/exp1-poem.pyz` | `c2e6c2deae42f5b64c5abe9ab722251aea07a720e930d8b71a802924b4a3e736` |

---

## 2. Information Boundary & Episode Contract

- **Allowed in support selection:** parameter tensor list `(name, shape)` from `api.info["tensors"]`, `limit = min(max_edit_params, int(0.03 * total_params))`, and `seed`.
- **Allowed in fixed adapter:** damaged checkpoint weights (`api.original(name)`), shapes, and `seed`.
- **Allowed in optimizer:** candidate coordinates $x \in \mathbb{R}^d$ and the single native development scalar `summary[model]["score"]` (higher is better) from `evaluate`.
- **Excluded from search:** `api.development()` (labels/inputs), `type="read"` (activations), logits, NLL, per-example scores, reference scores, LLMs, backprop, and autograd.
- **Hard limits:**
  - At most **49 successful forward requests** (`cap = min(49, max_passes, usage["forward_passes_max"])`).
  - At most **3% of parameter elements changed** (or tighter task `max_edit_params`).
  - Active time reserve: stop issuing forward calls when `time_remaining_sec < 12` (within harness 25-minute limit).
  - Read-only buffers; finite saved weights with $|w| \le 10{,}000$.
- **Seeded split (reused identically from `baselines/zo/adaptive.py`):**
  - `rng = np.random.default_rng(seed)` permutes `0..n_dev-1` and splits `[int(0.4*n), int(0.65*n)]` into `fit / screen / check`, each `spread(..., 1024)`; for `objective != "classification"`, `screen` is `spread(..., 48 if objective in ("asr", "audio_reconstruction") else 128)` and `check` is `spread(..., 192)`. `fit` is unused by scalar-only ZO.
- **Locked confirmation judge (post-search, untouched `check` split):**
  - Only the single finalist strictly beating baseline on `screen` (`best_screen_score > baseline_score`) is sent to `{"type": "evaluate", "model": "both", "examples": check}`.
  - Install finalist iff `math.isfinite(diff) and math.isfinite(se) and diff > 2.0 * se` (`diff = paired["difference_edited_minus_original"]`, `se = paired["standard_error"]`). Otherwise restore `{}` (0 edited elements).
  - No one-shot coarse-metric exception; judge statistics never feed another proposal.

---

## 3. Shared Sparse Support, Fixed Adapter, Directions & Domain

- **Independent RNG streams:**
  - `support_rng = np.random.default_rng(np.random.SeedSequence([seed, 1001]))`
  - `adapter_rng = np.random.default_rng(np.random.SeedSequence([seed, 1002]))`
  - `direction_rng = np.random.default_rng(np.random.SeedSequence([seed, 1003]))`
- **Sparse basis (`d <= 8` disjoint blocks):**
  - Given non-empty tensors in canonical `info["tensors"]` order and `limit`, set $d = \min(8, \text{limit}, \text{total\_params})$.
  - When there are $\ge d$ non-empty tensors, sample $d$ distinct tensors uniformly without replacement using `support_rng`, assigning block budget `cap_j = limit // d + (1 if j < limit % d else 0)`. For each tensor:
    - if `numel <= cap_j`, select the full tensor;
    - else if leading-axis row width `row_size = numel // shape[0] <= cap_j`, select `rows = cap_j // row_size` contiguous rows at seeded start offset;
    - else select a contiguous flat slice of length `cap_j` at a seeded start offset.
  - When fewer than $d$ non-empty tensors exist, partition tensors into up to $d$ disjoint contiguous slices summing to $\le \text{limit}$.
- **Fixed coordinate-to-edit adapter:**
  - Compact convex domain: $\mathcal{X} = \{x \in \mathbb{R}^d : \|x\|_2 \le R\}$ with **$R = 2.0$** ($D_{\mathcal{X}} = 4.0$).
  - Shared Euclidean projection: $\Pi_{\mathcal{X}}(x) = x$ if $\|x\|_2 \le R$, else $R \, x / \|x\|_2$.
  - On block $B_j$ with damaged weights $w_j^{(0)}$:
    - If $\|w_j^{(0)}\|_2 > 10^{-12}$: $\theta_{B_j}(x_j) = (1 + x_j) w_j^{(0)}$ (scale-invariant multiplicative scaling; $x_j=0$ is exact identity).
    - Else (all-zero block): $\theta_{B_j}(x_j) = 0.1 x_j s_j$ with fixed Rademacher $s_j \in \{-1, +1\}^{|B_j|}$ drawn from `adapter_rng`.
  - Realized values clipped to $[-10{,}000, 10{,}000]$ and verified finite.
- **Shared probe directions & initial scale:**
  - Pre-draw $T = 23$ i.i.d. directions $v_0, \dots, v_{22} \sim \mathbb{U}(\mathbb{S}^{d-1})$ from `direction_rng`.
  - Shared initial probe radius: **$\rho_0 = 0.5$** (step $t = 0$ evaluates identical probes $\Pi_{\mathcal{X}}(\pm 0.5 v_0)$ in all three arms).

---

## 4. Three Scalar-Only Arms (Verified Equations)

Let $S(x)$ denote the native scalar screen score (higher is better) and $F(x) = -S(x)$ the equivalent minimization objective. All arms start at $x_0 = 0 \in \mathbb{R}^d$ with baseline score $s_0 = S(x_0)$ (1 call). Exact same-weight score caching on `screen` is keyed by SHA-256 of realized sparse edits.

1. **Arm A — Fixed-step STP (`candidates/exp1-fixed-stp.pyz`):**
   - Constant probe radius $\alpha_t = \rho_0 = 0.5$ for $t = 0, \dots, 22$.
   - Evaluate $x_+ = \Pi_{\mathcal{X}}(x_t + \alpha_t v_t)$ and $x_- = \Pi_{\mathcal{X}}(x_t - \alpha_t v_t)$.
   - Move to $x_+$ if $S(x_+) > S(x_t)$ and $S(x_+) \ge S(x_-)$; else move to $x_-$ if $S(x_-) > S(x_t)$; else remain at $x_t$.
   - Finalist: $x_{23}$ if $S(x_{23}) > s_0$, else abstain.
2. **Arm B — Success-adaptive STP (`candidates/exp1-adaptive-stp.pyz`):**
   - Initial radius $\alpha_0 = \rho_0 = 0.5$; preregistered bounds $[\alpha_{\min}, \alpha_{\max}] = [0.015625, 2.0]$.
   - Same three-point comparison as Arm A.
   - Strict improvement ($\max(S(x_+), S(x_-)) > S(x_t)$) $\implies \alpha_{t+1} = \min(2 \alpha_t, \alpha_{\max})$.
   - Tie or loss ($\max(S(x_+), S(x_-)) \le S(x_t)$) $\implies \alpha_{t+1} = \max(0.5 \alpha_t, \alpha_{\min})$.
   - Finalist: $x_{23}$ if $S(x_{23}) > s_0$, else abstain.
3. **Arm C — POEM (`candidates/exp1-poem.pyz`; Ren & Luo, ICML 2025, Algorithm 1 in `scratch/poem.pdf`):**
   - Initial movement $r_\epsilon = \rho_0 / \sqrt{d} \in (0, D_{\mathcal{X}}]$, so $\mu_0 = r_\epsilon \sqrt{d} = \rho_0 = 0.5$ matches Arms A and B at $t = 0$.
   - Initialize $\bar{r}_{-1} = r_\epsilon$, $G_{-1} = 0$, $x_0 = 0$.
   - For $t = 0, \dots, 22$ ($T = 23$):
     - $\bar{r}_t = \max\{\bar{r}_{t-1}, \|x_t - x_0\|_2\}$
     - $\mu_t = \bar{r}_t \sqrt{\frac{d}{t + 1}}$
     - $x_+ = \Pi_{\mathcal{X}}(x_t + \mu_t v_t)$, $x_- = \Pi_{\mathcal{X}}(x_t - \mu_t v_t)$; evaluate $s_+ = S(x_+)$, $s_- = S(x_-)$
     - Projected-chord finite difference for $F = -S$ (reduces identically to $\frac{d}{2\mu_t}(s_- - s_+) v_t$ when unclipped):
       $$g_t = \frac{d \, (s_- - s_+)}{\|\Delta x\|_2^2} \Delta x \quad (\Delta x = x_+ - x_-, \text{ zero if } \|\Delta x\|_2 \le 10^{-12} \text{ or non-finite score})$$
     - $G_t = G_{t-1} + \|g_t\|_2^2$
     - If $G_t > 0$ and $\|g_t\|_2 > 0$: $\eta_t = \bar{r}_t / \sqrt{G_t}$, $x_{t+1} = \Pi_{\mathcal{X}}(x_t - \eta_t g_t)$; else $x_{t+1} = x_t$.
   - Post-loop output (Algorithm 1, Line 12): $\bar{r}_T = \max\{\bar{r}_{T-1}, \|x_T - x_0\|_2\}$, $\tau_T = \arg\max_{1 \le t \le T} \sum_{k=0}^{t-1} \bar{r}_k / \bar{r}_t$, $\bar{x}_{\tau_T} = \frac{\sum_{k=0}^{\tau_T-1} \bar{r}_k x_k}{\sum_{k=0}^{\tau_T-1} \bar{r}_k}$.
   - **Optional call #48:** Score $\bar{x}_{\tau_T}$ (or $x_T$ if $\bar{x}_{\tau_T}$ is already cached while $x_T$ is not) on `screen` if uncached and `passes < cap - 1`.
   - **Finalist:** Best-scoring evaluated candidate across all probes and optional call #48 with $S(x) > s_0$; else abstain.

---

## 5. Exact Forward Accounting & Pilot Metric

| Budget Component | Fixed STP | Adaptive STP | POEM |
|---|---:|---:|---:|
| Baseline (`model="original"` on `screen`) | 1 | 1 | 1 |
| 23 probe pairs (`model="edited"` on `screen`) | $\le 46$ | $\le 46$ | $\le 46$ |
| Optional final screened proposal (`model="edited"` on `screen`) | 0 | 0 | 0–1 |
| Locked confirmation (`model="both"` on `check`, only if improved) | 0–1 | 0–1 | 0–1 |
| **Maximum total calls** | **48** | **48** | **49** |

- **Development pilot panel (Milestone 1):** `task-05, task-06, task-10, task-12, task-21, task-35, task-38`, solver seed `1`, `--development-only` via `start_pilot` (49-call ceiling, CUDA offline evaluator). Both CIFAR tasks (`task-05` and `task-06`) stay visible.
- **Pilot scalar metric:** Mean over the 7 tasks of `accepted_gain / public_score_gap` (where `accepted_gain = difference_edited_minus_original` if `accepted` else `0.0`). Report coarse-metric confirmations separately (none occur in scalar-only arms), plus tied-pair rates and distinct feasible proposals.

---

## 6. Fresh-Testing Gate (Held-Out Panel Remains Closed)

No held-out / fresh evaluation is opened during Experiment 1 pilot screening. Opening a fresh panel requires:
1. Freezing one winning challenger archive (SHA-256 locked) after family-balanced development screening;
2. Upgrading `baselines/zo/evaluation/transfer.py` to accept a candidate archive and frozen case manifest with explicit fault seeds, example-split seeds, intact controls, and example IDs;
3. Verifying exact reproduction of an existing control case before new draws;
4. Verifying zero example-ID overlap and family-level partitioning before single-shot opening;
5. Applying the promotion rule (all runs valid/within budget, mean paired recovery increases, $\ge 2$ families improve, worst-quartile mean holds/improves, 0 intact-control regressions; first within-track, then vs. Moment + margin).
