# Repairing a neural network in 49 calls

*Zeroth-order optimization in BenchTheWeights, from a permutation of attention heads to a rank-one repair.*

Suppose two attention heads have swapped their keys. A line search can tell you how much to amplify one head. How would it tell you to exchange two of them?

Round 81 first solved a **matching problem** on the weights. It could propose a swap without spending a forward call. Then it spent its scarce evaluations on two questions. Does the swap improve the model? Can a small change in scale improve it further?

On 42 tasks, the starting solver recovered **7.44%** of the lost performance on average. R81 recovered **10.54%**. GPT-Neo alone supplied 2.08 of those 3.10 percentage points. The baseline solved no tasks on both seeds. R81 solved **one**. Later designs raised the retained mean to **11.45%** and still solved just that one task. The distinction matters when deciding which function to optimize.

[Objectives](#three-objectives) · [Round 81](#inside-round-81) · [Record progression](#what-changed-after-round-81) · [Bottleneck](#where-the-search-stalls) · [Live results](autoresearch/README.md)

> **Scope.** These are research records in this fork through R477. The [official rules](../src/benchtheweights/prompts/solver.md#rules) prohibit optimizers, numerical gradients and iterative fitting. R81 estimates slopes from scores and is ineligible for the official leaderboard. A *signed* evaluation verifies the submitted edits and measures performance on hidden examples.

## Three objectives

**1. Choose an edit on development data.** A frozen solver receives weights $W$ and proposes a sparse edit $\Delta$. It has no backpropagation. A [paired call](../src/benchtheweights/engine.py#L440-L448) evaluates both versions on the same examples $B$. With higher scores better, define

$$
d_i=s_i(W+\Delta)-s_i(W),\qquad
g_B(\Delta)=\frac{1}{|B|}\sum_{i\in B}d_i,\qquad
e_B=\frac{\operatorname{sd}(d_i)}{\sqrt{|B|}}.
$$

The [score](../src/benchtheweights/engine.py#L398-L410) can be classification accuracy, negative token loss or a reconstruction score. On a language model, maximizing $g_B$ minimizes token loss. On a classifier, a change in logits can leave accuracy flat until a prediction flips. Pairing lets us estimate uncertainty from the *differences*.

The inner objective is to minimize $-g_{\rm screen}(\Delta)$ over the edits the solver tries, including the option $\Delta=0$. It can change at most 3% of parameter entries, subject to a tighter task cap, and spend at most **49 charged calls** on diagnostics, screening and confirmation combined. The feasible candidates depend on earlier observations. A separate check can veto the winner.

**2. Compare solver programs.** Between rounds, Codex and Neon change the program. Within a trial the frozen program runs on its own. Let $S_0,S_*,S_{t,j}$ denote damaged, clean and repaired hidden scores for task $t$ and solver seed $j$, with task indices suppressed on the first two. For a positive clean-to-damaged gap the [verifier](../src/benchtheweights/verifier.py#L55-L61) reports recovery. The campaign averages its unclipped value.

$$
R_{t,j}=\frac{S_{t,j}-S_0}{S_*-S_0},\qquad
\bar R=\frac{1}{42}\sum_{t=1}^{42}\frac{R_{t,1}+R_{t,2}}{2}.
$$

Negative recovery counts. Both seeds see the same corruption. Hidden recovery ranks programs after evaluation. The inner solver never sees the clean score.

**3. Solve more tasks reliably.** Our target is four distinct tasks with $R_{t,j}\ge 0.75$ on **both** seeds. The count is $N_{75}=\sum_t \mathbf{1}\lbrace \min_j R_{t,j}\ge 0.75\rbrace$. Raising both seeds of one task from 93% to 100% adds roughly $7/42=0.17$ points to the mean and zero solves. Crossing from 74% to 76% adds only $2/42=0.048$ points and one solve.

### Why choose a direction before tuning a step?

In [stochastic three-points search](https://arxiv.org/abs/1902.03591) (Bergou, Gorbunov & Richtárik), draw a direction $d$ and choose the best measured step

$$
\alpha^{\star}\in\arg\max_{\alpha\in\lbrace -h,0,h\rbrace} g_{\rm screen}(\Delta+\alpha d).
$$

A cached center leaves two new measurements. If every sampled direction misses the damaged coordinates, tuning $h$ cannot fix the omission. In a [seven-task development pilot](autoresearch/waves/2026-12-01-exp1-pilot-report.md), fixed steps recovered 1.82% on average and adaptive steps 1.22% on the same random support. R81 uses the structure of the network to choose which coordinates can move.

## Inside Round 81

The [data split](autoresearch/checkpoints/00081/source/adaptive.py#L32-L60) assigns roughly 40% of shuffled development examples to fitting, 25% to screening and 35% to a final check, with size caps. The fit stage can minimize several cheap surrogate losses. The screen gives their proposals a common unit, paired gain. Only the finalist sees the check set.

### 1. Fit a starting repair

**Channel moments.** A normalization layer stores a reference mean $\mu$ and scale $s$. Compare them with the measured mean $m$ and scale $v$ of a channel. With scales floored away from zero, the [moment loss](autoresearch/checkpoints/baseline/source/moment_repair.py#L115-L174) is

$$
D(m,v;\mu,s)=\left(\frac{m-\mu}{s}\right)^2+\log^2(v/s).
$$

For up to 640 channels, one proposal matches convolution outputs to reference channels. The bars below average statistics from two fitting halves. Each possible match gets the cheaper of two signs. The solver minimizes the sum over one-to-one permutations.

$$
\pi^{\star}\in\arg\min_\pi \sum_i\min_{\sigma\in\lbrace -1,1\rbrace}
D(\sigma\bar m_{\pi(i)},\bar v_{\pi(i)};\mu_i,s_i).
$$

It then ranks whole cycles by how much $\log(1+D)$ falls on the weaker half. Keeping cycles intact prevents duplicated channels. A second [BatchNorm repair](autoresearch/checkpoints/00081/source/adaptive.py#L163-L204) directly matches moments. For $\rho=\operatorname{clip}(s/v,1/16,16)$ it sets $\gamma'=\rho\gamma$ and $\beta'=\beta+\rho\gamma(\mu-m)/s$, then remeasures downstream layers.

**Classification margins.** Let $z_{iy}$ and $z_{ir}$ be the correct and rival logits. The [margin solver](autoresearch/checkpoints/00081/source/margin_repair.py#L8-L127) asks for a displacement $a_{ir}=[\tau-(z_{iy}-z_{ir})]_+$ toward a target gap $\tau$. A satisfied pair gets target zero. The solver samples high-ranking and random rivals and caps the targets at their 98th percentile.

The $k$ columns of $X$ describe how candidate feature shifts, scalings and interactions change these margins. After normalizing the columns by root mean square, it solves [ridge regression](https://doi.org/10.1080/00401706.1970.10488634) (Hoerl & Kennard).

$$
b^{\star}=\arg\min_b \lVert Xb-a\rVert_2^2+k\lVert b\rVert_2^2.
$$

This gives a logit change $\delta z$. On held-out rows **within the fit split**, choose $\alpha$ from $0,0.25,0.6,1,1.75$ to minimize the mean of the cross-entropy losses $\ell_i=-\log\operatorname{softmax}(z_i+\alpha\delta z_i)_{y_i}$. The five steps reuse cached activations. The network still has to score the resulting edit on the screen.

### 2. Match query and key heads

Within [scaled dot-product attention](https://arxiv.org/abs/1706.03762) (Vaswani et al.), the logits depend on $QK^\top$. For a shared permutation $P$ of the feature coordinates, $(QP)(KP)^\top=QK^\top$. A one-sided change can break that alignment. Swapping two complete key heads likewise sends each query to a different set of keys.

How could the solver guess the old order? The [R76 matcher](autoresearch/checkpoints/00081/source/round_00081_stage1_sym.py#L824-L902) carried into R81 compares **rows of the projection weights**. For heads $i,j$, let $C_{ij}$ contain the cosine similarities between their rows, computed using just the even input columns. Repeat on the odd columns. For each half independently, solve

$$
A_{ij}=\frac{\operatorname{mean}_{a,b} C_{ij,ab}^2+
\operatorname{mean}_a C_{ij,aa}^2}{2},\qquad
\pi^{\star}\in\arg\max_\pi\sum_i A_{i,\pi(i)}.
$$

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/head-matching-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="figures/head-matching.svg">
  <img src="figures/head-matching.svg" alt="Both example affinity matrices match Q1 to K1, Q2 to K3 and Q3 to K2." width="748">
</picture>

*Figure 1. Illustrative affinities. On the even columns the swap scores 0.56 against 0.24 for the identity. The odd columns independently recover the same assignment.*

This is the [linear assignment problem](https://doi.org/10.1002/nav.3800020109) (Kuhn). The code passes $-A$ to [SciPy’s modified Jonker–Volgenant algorithm](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html). The two assignments must agree. On changed heads, each half must reach a mean affinity of 0.04 and a mean log ratio of 0.16 relative to the diagonal. These cutoffs are heuristics. Strong weight alignment alone cannot establish the original order.

The solver can now [reorder keys or inversely reorder queries](autoresearch/checkpoints/00081/source/round_00081_stage1_sym.py#L1459-L1490). Computing the assignments cost zero forward calls. Measuring $g_{\rm screen}$ costs a call. R81 protects the core of a winning permutation from continuous rescaling, since a fractional swap mixes the heads again.

### 3. Choose the support for continuous search

R81 combines that discrete branch with [R67’s scale search](autoresearch/rounds/00067.md). One innovation was to measure anomalies **after installing a strong starting repair** when one exists. A previous edit may already have fixed the downstream symptom. The solver also records the actual paired standard error separately. The baseline’s tie-break field sometimes contains negative log-likelihood, which would give an invalid signal-to-noise ratio.

When the call budget permits, [two fitting subsets](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L1438-L1484) provide channel statistics. A large output change is more informative if the input looked ordinary. The [module ranking](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L473-L524) combines deviations from peer layers, using medians and [median absolute deviations](https://doi.org/10.1080/01621459.1993.10476408).

$$
L=Z_{\rm gain}+Z_{\rm dispersion}+0.80 Z_{\rm DC}
+0.65 Z_{\rm weight}+0.80 Z_{\rm zero}.
$$

The terms measure amplification, channel spread, mean offset, weight magnitude and unusual zero columns. High $L$ prioritizes a layer for inspection. The coefficients are hand chosen. No model loss was minimized to fit them.

R81 [allocates up to three new blocks](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L1489-L1535). Each block becomes a one-dimensional problem.

| Direction | Weights being tested | Effect of $x=-1$ |
| --- | --- | --- |
| Scale a block $J$ | $W'_J=(1+x)W_J$ | Silence the block. At $x=-2$ its sign flips. |
| Scale an earlier edit | $W'=W+(1+x)\Delta$ | Undo the edit. |
| Scale only its smallest entries | $W'=W+\Delta_{\rm core}+(1+x)\Delta_{\rm tail}$ | Keep the core alone. |

With at least 256 edits in tensors of dimension two or higher, the [tail](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L745-L780) is the bottom quarter ranked by absolute change divided by the original tensor’s root mean square, floored at $10^{-5}$.

### 4. Optimize a scale from three scores

Hold the other edits fixed and write $f(x)=g_{\rm screen}(\Delta(x))$. Measure $f_-,f_0,f_+$ at $x_0-h,x_0,x_0+h$. For equal spacing, [finite differences](https://people.sc.fsu.edu/~jburkardt/m_src/differ_arbitrary/fornberg.pdf) give the slope and curvature of the interpolating parabola.

$$
b=\frac{f_+-f_-}{2h},\qquad
a=\frac{f_+-2f_0+f_-}{h^2},\qquad
p(u)=f_0+bu+\tfrac12 au^2.
$$

For $a\lt 0$, maximize $p(x-x_0)$ over the allowed interval by clipping $x_\star=x_0-b/a$ to its bounds. The [implementation](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L948-L970) also fits unequal steps, including $-0.35$ and $+0.45$ for the existing repair’s core. A flat response can trigger a direct test of removal or sign reversal.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/three-probes-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="figures/three-probes.svg">
  <img src="figures/three-probes.svg" alt="Of the three probes, 0.65 gives the highest measured gain. The parabola peaks at 0.975. A noise ratio of two moves the next probe 60 percent of the way there, to 0.845." width="748">
</picture>

*Figure 2. Worked example. Filled dots are observations. The dashed curve extrapolates beyond them. The open circle marks the fitted maximum, the dotted vertical line the next measurement.*

At $x=-0.65,0,0.65$ the gains are $-0.060,0.020,0.060$. The fitted peak lies at $0.975$. Suppose the largest of the three standard errors is $0.020$. The best improvement over the center gives $r=(0.060-0.020)/0.020=2$. This is a noise proxy, since we have no estimate of the covariance between probes.

R81 [shrinks the extra move](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L1024-L1038) from the **best measured position** toward the fitted peak.

$$
\lambda=\frac{r^2-1}{r^2+1}=0.6,\qquad
x_{\rm next}=0.65+0.6(0.975-0.65)=0.845.
$$

With positive uncertainty it skips extrapolation when $r\le 1$ or $\lambda\le 0.05$. The proposed move must be at least $0.15$. The fourth probe measures the actual gain at $0.845$.

<details>
<summary>Reproduce the fourth probe in plain Python</summary>

This is the equally spaced, concave case from the figure. The [full search](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L1263-L1334) also checks bounds, budget and minimum move size.

```python
h = 0.65
left, center, right = -0.060, 0.020, 0.060
slope = (right - left) / (2 * h)
curvature = (right - 2 * center + left) / h**2
peak = -slope / curvature     # centered at x = 0
best = h                      # right probe won
r = (right - center) / 0.020
shrink = (r**2 - 1) / (r**2 + 1)
print(round(best + shrink * (peak - best), 3))  # 0.845
```

</details>

### 5. Decide whether to keep the edit

R81 allows up to **12 extra refinement screens** within the 49 calls, including at most [one joint move](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L1361-L1382) on two sensitive axes. Repeatedly maximizing a noisy score can select a lucky measurement. R81 raises the required margin with the number of queries. [Zrnic & Jordan](https://arxiv.org/abs/2011.09462) motivate the concern about selection. The solver’s thresholds are empirical and carry no formal coverage guarantee.

<details>
<summary>How large a screening gain is enough?</summary>

Write $g,e$ for the candidate gain and standard error, $g_p,e_p$ for the current leader, and $\eta=\tfrac12\log(\max(2,q))$ after $q$ queries. With positive standard errors and no leader, the [screening rule](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L1059-L1097) requires $g/e\gt \sqrt{2.25^2+1.5\eta}$. To add an edit to a leader, the improvement $g-g_p$ must exceed all three thresholds below.

- $0.02\lvert g_p\rvert$ for a relative improvement
- $0.45\sqrt{1+\eta}\max(e,e_p)$ to account for noise and repeated queries
- $10^{-7}$ as a numerical floor

The solver also requires $g/e\gt \sqrt{2^2+\eta}$ and $g/e\ge\min(0.92g_p/e_p,3)$ for a positive parent gain. A standalone replacement of a weak leader uses 0.04 and 0.55 in the margin and a floor of $\sqrt{2.1^2+\eta}$.

</details>

The [final check](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L1884-L1909) compares one finalist with the received model on untouched examples. Keep it if $g_{\rm check}\gt 2e_{\rm check}$. Otherwise restore $W$. The [few-shot classifier](autoresearch/checkpoints/00081/source/fewshot.py) has its own confirmation rule.

**What won in the replay?** The 84 trials used 3,900 calls. In 46 trials the solver used all 49. Continuous refinement won 16 screens and passed 15 checks. Both trials reaching 75% came from a discrete query permutation with 48-channel head blocks on the same task. In a separate [fresh ablation](autoresearch/README.md#fresh-ablation--qk-permutation-off), disabling whole-head matching tied the full solver in four of four cases. One fault was highly repairable. Those four cases give little evidence about how often it recurs.

## What changed after Round 81?

The [R81 proposal](autoresearch/rounds/00081.md) gained 7.84 percentage points on development and tied its parent on three fresh comparisons. The campaign [replayed the identical archive at R188](autoresearch/rounds/00188.md), 107 rounds later, on all 42 released tasks. That is why the following [signed history](autoresearch/README.md#signed-comparisons) has two round numbers. Changes use unrounded scores and compare with the incumbent at evaluation time. Wins, ties and losses compare two-seed task means.

| Design | Evaluated | Main change | Mean recovery | Change (pp) | W / T / L |
| --- | --- | --- | ---: | ---: | ---: |
| [Moment + margin](autoresearch/checkpoints/baseline/source/) | Baseline | Match statistics and fit class margins | 7.44% | — | — |
| [R182](autoresearch/rounds/00182.md) | [R186](autoresearch/rounds/00186.md) | Screen a specialist against the baseline | 8.65% | +1.21 | 1 / 39 / 2 |
| [R76](autoresearch/rounds/00076.md) | [R187](autoresearch/rounds/00187.md) | Rank permutations from weights | 9.52% | +0.87 | 4 / 37 / 1 |
| [R81](autoresearch/rounds/00081.md) | [R188](autoresearch/rounds/00188.md) | Protect swaps and refine scales | 10.54% | +1.01 | 9 / 31 / 2 |
| R420 | [R420](autoresearch/rounds/00420.md) | Estimate scale from peer layers | 10.58% | +0.05 | 3 / 36 / 3 |
| [R415](autoresearch/rounds/00415.md) | [R435](autoresearch/rounds/00435.md) | Reserve calls for other repair families | 11.00% | +0.42 | 8 / 30 / 4 |
| R443 | [R443](autoresearch/rounds/00443.md) | Search a rank-one direction | **11.45%** | **+0.45** | 2 / 39 / 1 |
| R476 | [R476](autoresearch/rounds/00476.md) | Combine compatible edits, failed transfer | 11.56% | +0.10 | 1 / 41 / 0 |

**Read the lineage separately.** R182 built on R76 and required the specialist to beat the baseline’s screening gain and twice its own standard error. A conservative fallback can leave a better repair unexplored. In a [seven-case comparison](autoresearch/README.md#wave-2-matched-r81-reference), one router deferred every time and finished 0.98 points behind R81. R420 and R415 were separate descendants of R81. R443 inherited R415.

### R420 and R415 changed where to look

**R420 estimated a common scale.** Multiply an entire normalization vector $w$ by three. A within-layer outlier test may find nothing. Let $m$ be a reference from comparable layers. On reliable coordinates the estimate

$$
\hat\alpha=\operatorname{median}_j(w_j/m_j)
\in\arg\min_\alpha\sum_j |w_j/m_j-\alpha|
$$

is near three if the peers agree. Dividing $w$ by $\hat\alpha$ gives a candidate. The attribution is weak. In the 42-task development pass, 32 tasks scored a new proposal and none of those proposals won. The signed increase of 0.05 points cannot establish that the scale estimate caused it.

**R415 changed the allocation of calls.** A typical split was 40 for the main search, eight for other families and one for confirmation. If the leader barely cleared the noise or progress stalled, the solver rotated through alternatives such as clipping a spike, correcting a bias or borrowing a scale from a peer. Each still competed on $g_{\rm screen}$. This tests an exploration idea motivated by [BenchTheWeights §5.3](https://arxiv.org/html/2611.37936v1#S5.SS3). On development task 28 a peer-based edit passed confirmation and raised recovery from 16.35% to 23.43%. R435 evaluated the unchanged R415 program.

### R443 chose a direction analytically and a distance empirically

Suppose a few input channels push many output means away from their peers. For output means $y_i$ and variances $v_i$, define the spread

$$
E(y)=\sum_i\frac{(y_i-\bar y)^2}{\max(v_i,\operatorname{median}_{j:v_j\gt 0} v_j)}.
$$

**Choose columns.** Using one fitting subset and even output rows, R443 greedily selects up to eight input columns. At each step it looks for the largest credible decrease in $E$ from reversing a column’s contribution. In centered, variance-scaled coordinates, with residual $r$ and column contribution $a_j$, the decrease is $\lVert r\rVert^2-\lVert r-2a_j\rVert^2=4(r^\top a_j-\lVert a_j\rVert^2)$.

**Choose a rank-one change.** Let $A$ contain those columns, $\mu$ their input mean and $c=A\mu$. We need $q^\top\mu=1$ to remove $c$ exactly. Among such vectors, minimize the variance of the scalar projection using a diagonal matrix $D$ of floored input variances.

$$
q^{\star}=\arg\min_{q^\top\mu=1}q^\top Dq
=\frac{D^{-1}\mu}{\mu^\top D^{-1}\mu},\qquad
A(t)=A-tc(q^{\star})^\top.
$$

Now $A(t)\mu=(1-t)c$. At $t=1$ the mean contribution disappears. At $t=2$ it reverses. To see the geometry, set $u=D^{-1/2}\mu/\lVert D^{-1/2}\mu\rVert$. Then

$$
A(t)D^{1/2}=AD^{1/2}(I-tuu^\top).
$$

At $t=1$ this projects out $u$. At $t=2$ it is a [Householder reflection](https://doi.org/10.1145/320941.320947) and preserves $ADA^\top$ in exact arithmetic. This covariance statement applies to the diagonal approximation.

**Choose the distance.** Freeze the columns and coefficients. Require reflection to reduce $E$ relative to both the unchanged layer and removal, with a margin over removal, on both row halves of both fitting subsets. Once that test passes, measure paired gains to choose $t$.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/centroid-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="figures/centroid.svg">
  <img src="figures/centroid.svg" alt="Projection removes the horizontal component and reflection reverses it. On task 12 the screening gain peaks at removal, 0.026958. The separate check gives 0.020383." width="748">
</picture>

*Figure 3.* Left, one row in variance-scaled coordinates. Right, R443 on BERT, development task 12, seed 1. Bars show one paired standard error. The two estimates at $t=1$ are offset for visibility.

The proxy favored reflection. **Removal won the screen** with gain 0.026958, versus 0.025246 for both damping and reflection. The separate check measured $0.020383\gt 2\times0.004911$. That check compares removal with the damaged model. It cannot establish that removal beats reflection. On the development evaluation, recovery rose from 10.37% to 11.62%.

### Why 11.56% did not replace 11.45%

[R476](autoresearch/rounds/00476.md) asked whether a runner-up contained one useful change missing from the leader $B$. Inspired by the compatibility problem in [TIES-Merging](https://arxiv.org/abs/2306.01708) (Yadav et al.), it split the donor into shared edits $A$ with identical replacement values and complementary edits $C$.

Estimate the extra contribution as $m=g(A\cup C)-g(A)$. Drop negative values. A positive $m$ at least as large as $e(A\cup C)+e(A)$ qualifies directly. Weaker evidence requires a replicated anomaly. Finally measure $g(B\cup C)$, since the effect of $C$ can change in a different context.

One task improved and 41 tied. The signed mean reached 11.56%, the intact control passed and the fresh damaged case tied at 16.44%. The promotion rule required a fresh gain. **R443 remained the retained solver.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/task-mix-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="figures/task-mix.svg">
  <img src="figures/task-mix.svg" alt="R188 has a positive bootstrap interval. R420, R435 and R443 span zero. The discarded R476 touches zero." width="748">
</picture>

*Figure 4. Dots mark retained comparisons and the diamond marks R476. Bars span the middle 95% of 2,000 paired task-bootstrap resamples. Each row compares against the incumbent at that evaluation.*

The [bootstrap](https://doi.org/10.1214/aos/1176344552) here [resamples 42 task differences](autoresearch/harness/btw42_wave.py#L59-L73), after averaging seeds within each task. R81’s advantage over R76 stays positive across the central 95% of resampled means. The next three retained gains all span zero. This measures sensitivity to task mix. It cannot account for adaptive selection across hundreds of rounds or predict the effect of a new corruption.

## Where the search stalls

For R457–R477, Codex and Neon each tried a new solver on the same primary target in each round. Of 21 paired assignments, 14 started below 75% on seed 1. The other seven revisited task 10, which the parent already solved.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/bottleneck-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="figures/bottleneck.svg">
  <img src="figures/bottleneck.svg" alt="On targets below 75 percent, 17 checks scored no new edit, ten scored one but lost, and one was unknown. Both improvements were on task 10." width="748">
</picture>

*Figure 5. One column per round, grouped by starting recovery. Open circles mean no verified score for the new edit, filled circles mean it was scored and lost, diamonds mark a gain on both seeds. The question mark is an unknown result.*

Below 75%, **17 of 28 checks produced no score for a new edit**. One result was unknown. **All ten changes that reached the screen lost to the existing search**. Nine of those ten came from Neon. More proposals reached evaluation, yet none displaced the incumbent.

Both gains came on task 10. Neon at R457 and Codex at R463 produced the same confirmed first-seed edit. Recovery rose from 92.73% to 99.73% on both seeds. Each experiment improved an already-solved case. Neither added a solve.

What would help most? First distinguish a missing proposal from a bad direction. Across all 42 checks, 20 of the 29 that scored no new edit finished below the 49-call cap. For those, log the first filter that rejected the proposal and replay one rejected edit using a spare screen, preserving confirmation. For the ten scored losses, hold the call budget fixed and compare a different support against another step on the same support. Measure how often each wins the screen, survives the check and crosses 75% on both seeds.

<details>
<summary>How to reproduce the counts and figures</summary>

Filter the [development ledger](autoresearch/development.tsv) to rounds 457–477 and `case == "target"`. Pair by round and task. This gives 42 checks across 11 distinct tasks. Exclude the 23 selectively chosen transfer checks. A second seed runs only after a first-seed gain. Repeated targets and Neon’s access to Codex proposals make these descriptive counts.

| Target group | Author | No new edit scored | Scored and lost | Two-seed gains | Unknown |
| --- | --- | ---: | ---: | ---: | ---: |
| Below 75% | Codex | 12 | 1 | 0 | 1 |
| Below 75% | Neon | 5 | 9 | 0 | 0 |
| Task 10 | Codex | 6 | 0 | 1 | 0 |
| Task 10 | Neon | 6 | 0 | 1 | 0 |

The [frozen snapshot](https://github.com/tkharisov7/BenchTheWeights/tree/b957508876a47b3aa9e491c81e216d37f0c224bf/zo-baseline/autoresearch) covers 471 finalized rounds through R477. The [signed ledger](autoresearch/results.tsv) records archive identities and scores. The [R81 checkpoint](autoresearch/checkpoints/00081/) includes source. The replay call counts, winning edit identities, task-level comparisons and development examples come from archived traces. Only aggregates are included here.

The [plot script](figures/render.py) reads the public ledgers for round outcomes and mean changes. It includes the two worked examples, task 12 estimates and archived bootstrap endpoints. To rebuild all ten SVGs, run `python zo-baseline/figures/render.py` from the fork root with NumPy, Matplotlib and [SciencePlots](https://github.com/garrettj403/SciencePlots) installed. The figures use the `science` and `no-latex` styles, with Nicolas Rougier’s [Scientific Visualization](https://github.com/rougier/scientific-visualization-book) as a design reference. Light and dark SVGs follow the [GitHub Readme Stats theme example](https://github.com/anuraghazra/github-readme-stats#use-githubs-new-media-feature). The archived render used SciencePlots 2.2.0, Matplotlib 3.6.3 and NumPy 1.26.4.

</details>

[Live dashboard](autoresearch/README.md) · [Evaluation protocol](autoresearch/waves/search-protocol.md) · [Research harness](autoresearch/harness/README.md)
