# Repairing a neural network in 49 calls

*How Round 81 turned weight repair into a matching problem and a handful of one-dimensional searches.*

Imagine that two attention heads have swapped their keys. You can read millions of weights, but you can afford only 49 calls to the network. Which weights should you perturb first?

One part of Round 81 asks a cheaper question. **Which query and key heads look as though they belong together?** The matching algorithm needs no forward calls to propose a permutation. Testing that proposal costs a call. In the 42-task replay, both trials that reached the 75% solve threshold ended with a query-head permutation.

Mean recovery climbed from **7.44% to 10.54%**. One task, GPT-Neo, accounted for 2.08 of those 3.10 percentage points. By Round 477, recovery had climbed again, yet the retained solver still solved only one task on both seeds. Why was it so hard to get a second one?

[Round 81](#inside-round-81) · [Later records](#what-changed-after-round-81) · [Live results](autoresearch/README.md) · [Frozen R81 source](autoresearch/checkpoints/00081/source/)

> **Research scope.** This fork studies zeroth-order optimization. The [benchmark rules](../src/benchtheweights/prompts/solver.md#rules) prohibit optimizers, numerical gradients and iterative fitting. R81 estimates slopes from forward scores. The numbers here are local research results, ineligible for the official leaderboard. “Signed” means the evaluator verified the edits and scored them on hidden examples.

## What can a forward call tell us?

There are two searches. In the current campaign, Codex and Neon propose changes to the solver program between rounds. Within a trial, a frozen program tries to repair one network without calling a language model. The **49-call budget belongs to that inner search**, including activation diagnostics and paired evaluations. At most 3% of parameter elements may change, subject to any tighter task limit.

Let $W$ be the received weights and $\Delta$ a proposed edit. A paired evaluation compares two models on the same development examples $B$. For a higher-is-better score $S$, the solver sees a gain

$$
g_B(\Delta) = S_B(W+\Delta) - S_B(W)
$$

and an estimate of its standard error. Pairing matters. If both models struggle on the same examples, the differences can be much less noisy than either score alone.

**Zeroth order** describes the information available to the optimizer. It can ask for function values without access to backpropagation. For example, a [three-point search](https://arxiv.org/abs/1902.03591) picks a direction $d$, tests $+hd$ and $-hd$ around its current edit, and keeps the best of the three positions. With the center cached, the two new scores cost two calls.

What if every direction leaves the damaged weights untouched? A different step size cannot reach them. In a [seven-task pilot](autoresearch/waves/2026-12-01-exp1-pilot-report.md), fixed-step search recovered 1.82% on average and adaptive steps recovered 1.22% on the same random support. That small development comparison led to a different question. **Can the network tell us which directions to try?**

## Inside Round 81

### 1. Keep a strong starting repair

The [Moment + margin baseline](autoresearch/waves/search-protocol.md) looks for mismatches between observed channel statistics and stored normalization statistics. For classifiers it can also adjust the score gap between the correct class and its strongest rivals. R81 runs this search first and remembers its best positive edit, if it finds one.

Before searching, the solver [shuffles and splits the development set](autoresearch/checkpoints/00081/source/adaptive.py#L32-L60) into roughly 40% for fitting proposals, 25% for screening and 35% for a final check, with caps on split sizes. It caches the score of each edit and saves the paired standard error separately. That detail matters because the baseline’s tie-break value can contain a negative log-likelihood instead.

### 2. Look for broken correspondences

Within an attention head the logits depend on $QK^\top$. If $P$ permutes feature coordinates, applying it to both sides preserves the product.

$$
(QP)(KP)^\top = QPP^\top K^\top = QK^\top
$$

A one-sided change can break that correspondence. Swapping whole key heads likewise makes a query attend through another head’s keys. The identity explains why relative alignment matters. It cannot tell us the original ordering.

R81 compares the **rows of the query and key weight matrices**. It computes cosine similarities separately on even and odd input columns. For each possible head pair it scores the resulting block of similarities using the average squared entry and the average squared diagonal entry, weighted equally.

![Two toy affinity matrices independently pair query 2 with key 3 and query 3 with key 2.](figures/head-matching.svg)

On each half, a one-to-one assignment maximizes total affinity. The [head matcher](autoresearch/checkpoints/00081/source/round_00081_stage1_sym.py#L824-L902) requires both assignments to agree and checks the strength of the match. In the toy example, both halves choose the swap. The solver can [reorder the keys or apply the inverse permutation to the queries](autoresearch/checkpoints/00081/source/round_00081_stage1_sym.py#L1459-L1490). Only a measured gain makes a proposal competitive.

This was already a strength of [R76](autoresearch/rounds/00076.md). R81 combined that discrete search with a more selective version of [R67’s continuous refinement](autoresearch/rounds/00067.md). A successful permutation gets special treatment. R81 skips rescaling its core, because a fraction of a swap can mix two heads that the solver just separated.

### 3. Search along a few meaningful directions

Suppose one channel is too loud. Scaling a whole block $W_J$ gives us a single knob, $W'_J=(1+x)W_J$. At $x=-1$ the block goes silent. At $x=-2$ its sign flips. For an existing repair, a different knob changes the **edit** itself, $W'=W+(1+x)\Delta$. Here $x=-1$ undoes the edit.

To choose a block, R81 looks for outliers in the weights. When calls permit, it also [checks channel statistics](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L1438-L1484) on two fitting subsets. An unusual signal at a layer’s output is more interesting if it was absent at the input. This helps avoid trying to repair the same symptom at every downstream layer.

R81 can [allocate up to three new blocks](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L1489-L1535). It can also ask whether small changes in the existing repair are worth keeping. With at least 256 edits in tensors of two or more dimensions, it ranks those entries by $|\Delta_i|$ divided by the original tensor’s root mean square. The [bottom quarter](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L745-L780) can be switched off together and tested in one call.

**How far should a knob move?** Hold the other edits fixed. Write $f_-,f_0,f_+$ for the paired gains at $x_0-h,x_0,x_0+h$. For equally spaced probes, the quadratic through those points has slope $b$ and curvature $a$ at the center.

$$
b=\frac{f_+-f_-}{2h}, \qquad
a=\frac{f_+-2f_0+f_-}{h^2}, \qquad
x_{\star} = x_0-\frac{b}{a}
$$

The peak is useful only for a concave fit. R81 clips it to the allowed range. The [actual fitter](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L948-L970) also handles unequal spacing, which matters for the existing repair’s core probes at $-0.35$ and $+0.45$.

![Worked example. Three toy scores give a fitted peak at 0.975. The next probe is 0.845, between the best measurement and the peak.](figures/three-probes.svg)

In this example the best probe improves on the center by $0.060-0.020=0.040$. Suppose the largest standard error among the three scores is $0.020$. The signal-to-noise ratio is $r=2$. R81 [shrinks the move](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L1024-L1038) from the **best measured position** toward the fitted peak.

$$
\lambda=\frac{r^2-1}{r^2+1}=0.6, \qquad
x_{\mathrm{next}}=0.65+0.6(0.975-0.65)=0.845
$$

For positive uncertainty, the solver skips this step when $r\leq 1$ or the shrinkage factor is tiny. Even at $r=2$ the fit earns just one more experiment. The solver still has to measure the score at $0.845$.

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

### 4. Give the winner one independent check

R81 removed R67’s broader random search. It allows at most **12 new refinement screens** inside the remaining budget and at most one joint move along two promising axes. [The screening threshold](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L1059-L1097) gets stricter as it tries more variants. This is a heuristic for selection bias.

On the [ordinary confirmation path](autoresearch/checkpoints/00081/source/round_00081_symps_zo.py#L1884-L1909), one finalist faces the untouched check split. Keep it only when $g_{\mathrm{check}}>2\,\mathrm{SE}_{\mathrm{check}}$. Otherwise restore the received weights. A separate [few-shot classifier path](autoresearch/checkpoints/00081/source/fewshot.py) has its own check.

The 84 replay trials used 3,900 calls. In 46 trials the solver spent all 49. Refinement won the screen 16 times and survived confirmation 15 times. Both solves came from the discrete branch, with 48-channel head blocks. That distinction matters when reading the [fresh ablations](autoresearch/README.md#fresh-ablation--qk-permutation-off). Disabling Q/K whole-head matching tied the full solver on all four fresh cases tested. A winning edit on the released damage tells us little about how often a different fault will trigger it.

## What changed after Round 81?

There is a 107-round gap between the [R81 proposal](autoresearch/rounds/00081.md) and [its signed evaluation at R188](autoresearch/rounds/00188.md). The original proposal gained 7.84 percentage points on development, then tied its parent on three fresh comparisons. The campaign later replayed the **same archive** on all 42 tasks. The fresh test asked about transfer to other damage. The replay asked how much the solver recovered on the released tasks.

For a task with a positive clean-to-damaged gap, the verifier computes

$$
\text{recovery}=\frac{S_{\mathrm{repaired}}-S_{\mathrm{damaged}}}{S_{\mathrm{clean}}-S_{\mathrm{damaged}}}.
$$

Closing three quarters of that gap counts as a solve. If an edit makes the damage worse, its negative recovery counts in the mean. We average two solver seeds on the same corruption, then weight all 42 tasks equally. For this project, a robust solve means the **same task** reaches 75% on both seeds.

### The order of the records

Here is the [signed history](autoresearch/README.md#signed-comparisons) through R477. “Design” identifies the program. “Scored” identifies the round that evaluated it against the incumbent at that time. Deltas use unrounded scores.

| Design | Scored | Main idea | Mean recovery | Change (pp) |
| --- | --- | --- | ---: | ---: |
| [Moment + margin](autoresearch/checkpoints/baseline/source/) | Baseline | Match statistics and repair class margins | 7.44% | — |
| [R182](autoresearch/rounds/00182.md) | [R186](autoresearch/rounds/00186.md) | Let a specialist compete with the baseline | 8.65% | +1.21 |
| [R76](autoresearch/rounds/00076.md) | [R187](autoresearch/rounds/00187.md) | Rank permutations from weights alone | 9.52% | +0.87 |
| [R81](autoresearch/rounds/00081.md) | [R188](autoresearch/rounds/00188.md) | Combine matching and selective scale search | 10.54% | +1.01 |
| R420 | [R420](autoresearch/rounds/00420.md) | Compare a layer with its peers | 10.58% | +0.05 |
| [R415](autoresearch/rounds/00415.md) | [R435](autoresearch/rounds/00435.md) | Reserve calls for other repair families | 11.00% | +0.42 |
| R443 | [R443](autoresearch/rounds/00443.md) | Test a rank-one change to a hidden layer | **11.45%** | **+0.45** |

R182 built on R76. Its specialist had to beat both the baseline’s screening gain and twice its own standard error. Falling back to the baseline could still mean leaving a better proposal unexplored. In a [seven-case comparison](autoresearch/README.md#wave-2-matched-r81-reference), one router deferred all seven times and finished 0.98 points behind R81.

R420 and R415 were **alternative descendants of R81**. R443 inherited R415. Reading the table as a sequence of patches would give the wrong algorithm.

### R420 and R415 changed where to look

**R420 used neighboring layers as a reference.** Imagine multiplying every entry of a normalization scale vector $w$ by three. No individual coordinate looks unusual compared with its neighbors in that vector. But if $m$ is a robust reference from similar layers, the median of $w_j/m_j$ over reliable denominators may be close to three. Dividing $w$ by that estimate gives a candidate repair. In the 42-task development pass, 32 tasks scored a new proposal and none of those proposals won. The small signed gain alone cannot establish that the scale correction caused it.

**R415 put a price on another attempt.** A typical budget was $40+8+1$ calls. The first search could use 40, other repair families got a reserve of eight, and one call remained for confirmation. A weak gain or a plateau could trigger a switch. Instead of testing another near-duplicate, try clipping a spike, correcting a bias, changing a channel, or borrowing a scale from a peer layer. On development task 28, a peer-based edit passed confirmation and recovery increased from 16.35% to 23.43%. R415 initially missed a full evaluation slot. [R435](autoresearch/rounds/00435.md) scored the unchanged program.

### R443 found a direction, then tested the distance

R443 used R415’s reserve to test a specific hypothesis. A few input channels might push many outputs of a hidden layer in the wrong direction.

Take the selected columns of the weight matrix, denoted by $A$, and their input mean $\mu$. They contribute $c=A\mu$ to the mean output. Pick a vector $q$ with $q^\top\mu=1$. A rank-one change lets one scalar control the entire contribution.

$$
A(t)=A-tcq^\top \qquad\Longrightarrow\qquad A(t)\mu=(1-t)c
$$

At $t=1$ the contribution disappears. At $t=2$ it reverses. The solver chooses $q=D^{-1}\mu/(\mu^\top D^{-1}\mu)$, where $D$ contains floored input variances on its diagonal. This discounts noisy coordinates. At $t=2$ the reflection also preserves $ADA^\top$ in exact arithmetic, a useful property under that diagonal approximation.

R443 picks up to eight columns using one fitting subset and even output rows. It freezes that choice, then requires reflection to beat both the unchanged layer and removal on a proxy for the spread of output means, weighted by inverse variance. The test must pass on both row halves and both fitting subsets. The model’s score decides how far to move.

![On development task 12, removing the contribution scored 0.026958. Damping and reflecting each scored 0.025246. The winner passed confirmation.](figures/centroid.svg)

On this BERT example, the analytic test favored reflection. **The best measured edit was removal.** Its paired gain on the reserved split was $0.020383$, above $2\times0.004911$. These are native score differences. On the separate development evaluation, recovery rose from 10.37% to 11.62%. This example shows how the solver chose an edit. The suite-wide gain comes from a different evaluation.

## Why 11.56% did not replace 11.45%

[R476](autoresearch/rounds/00476.md) asked whether a runner-up edit contained one useful change missing from the winner. It separated the shared entries, checked the evidence for the extra part, and tested adding that part to the winner. Mean signed recovery reached **11.56%**. The intact control passed, but the fresh damaged case tied. The campaign required improvement there, so **R443 remained the retained solver**.

Averages also obscure how rarely the winner changed an outcome. R443 improved two task means, tied 39 and regressed one. The figure below [resamples the 42 paired task differences](autoresearch/harness/btw42_wave.py#L59-L73) 2,000 times. Each marker compares a candidate to the incumbent it faced. The bars show how sensitive the mean is to the mix of tasks.

![R188 gained 1.015 points with a positive bootstrap range. The ranges for R420, R435 and R443 span zero. R476 touches zero and failed fresh transfer.](figures/task-mix.svg)

R81’s advantage over R76 stays positive across the middle 95% of these resamples. The intervals for the next three retained gains all include zero. Resampling existing tasks cannot tell us how the solver will handle new damage, or correct for choosing candidates after hundreds of experiments.

The baseline solved zero tasks on both seeds. R81 solved one. R443 still solved one. **For the next round, I’d start with a failed repair and find out where it failed.** Did the solver propose an edit? Did it spend a call testing it? Did the gain survive confirmation? If no candidate reached the evaluator, tuning the step size would answer the wrong question.

---

### Reading the evidence

This is a snapshot [through R477](https://github.com/tkharisov7/BenchTheWeights/tree/1748f8e2084f88e0f79fad4cae95e6af694acecb/zo-baseline/autoresearch). The first two figures use illustrative numbers. The third summarizes the task 12 development trace for R443, seed 1. The last uses aggregate signed comparisons. The R81 call counts and winning edits come from its replay trace. The [public ledger](autoresearch/results.tsv) records archive identities and scores. Later round reports summarize the evaluations, while the [R81 checkpoint](autoresearch/checkpoints/00081/) also includes source code.

[Live dashboard](autoresearch/README.md) · [Paired development checks](autoresearch/development.tsv) · [Evaluation protocol](autoresearch/waves/search-protocol.md) · [Research harness](autoresearch/harness/README.md)
