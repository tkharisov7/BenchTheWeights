# Can a looped transformer choose which repairs to try together?

Suppose two faults mask each other. Fixing either one alone leaves accuracy unchanged. Given nine possible edits and enough time to test only four of the 36 pairs, which four would you try?

We trained a 2,593-parameter transformer from scratch to rank pairs using observations from individual edits. **Four passes through the same block solved 96.86% of synthetic sign-flip cases, compared with 96.14% for one pass.** Removing a necessary edit had a much larger effect. Even when we tried every remaining pair, the solve rate fell to 11.20%.

This CPU experiment isolates selection from a supplied set of repairs. We gave each solver the candidate locations and the type of edit. Finding those options in a damaged network remains an open problem. These are offline simulations on random networks, separate from the [42-task zeroth-order campaign](../zo-baseline/autoresearch/README.md).

## Reproduce the experiment

Run from the repository root in an environment with PyTorch installed. The [script](pilot.py) generates the inputs in memory and prints results for every training seed. It needs no downloaded checkpoints, datasets, GPU or API keys.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -Bu looped-wsp/pilot.py > /tmp/looped-wsp-results.txt
diff -u looped-wsp/results.txt /tmp/looped-wsp-results.txt
```

The [reference output](results.txt) used Python 3.14.10 and PyTorch 2.9.1+cu128 on CPU with one thread. The benchmark runtime pins an older PyTorch version. Numerical results can vary across builds. The script checks the simulated clean and damaged predictions against the repository model, verifies exact restoration by the injected pair, and checks the edit and request budgets.

## Results

A solve recovers at least 75% of the accuracy lost to the two faults on hidden examples. Of 512 fresh networks, 509 had a positive gap in each condition. Each column reports the percentage solved among those networks. We averaged the learned methods over three training seeds.

| Selection method | Simulated requests | Sign flips | Column reversals |
| --- | ---: | ---: | ---: |
| Sum of individual accuracies | 15 | 76.82% | 82.91% |
| Additive logit estimate | 15 | 88.02% | 90.96% |
| MLP | 15 | 95.81% | 95.22% |
| One transformer block | 15 | 96.14% | 95.02% |
| Four uses of the same block | 15 | 96.86% | 95.22% |
| Four uses with logarithmic input injection | 15 | 96.27% | 95.22% |
| Exhaustive pairs | 47 | 99.02% | 97.25% |

The extra three loops gained 0.72 percentage points on sign flips and 0.20 on reversals. The paired 95% bootstrap intervals were [0.13, 1.31] and [−0.07, 0.52] points. The latter includes zero. Both transformer depths used the same parameter count and number of training updates. Four loops cost more compute. The intervals resample matched test episodes 4,000 times after averaging over training seeds, so they condition on the fitted models.

### When neither individual repair helps

In 20 sign-flip cases and 22 reversal cases, neither correct edit improved screening accuracy alone, yet applying both did. The four-step model solved 16–17 of those 20 cases and 17–18 of the 22 across seeds. Ranking pairs by the sum of their individual accuracies solved 5 and 6 respectively. The [per-seed output](results.txt) also records how often the shortlist contained the exact pair. Other edits can restore enough accuracy to count as a solve.

### When the solver lacks a necessary repair

We omitted each of the nine actions in turn. Each replay used 38 requests to evaluate the damaged network, all eight remaining singles, all 28 pairs and a final confirmation. We grouped outcomes by whether the omitted action was necessary only after the solver selected its answer.

| Omitted action | Sign flips | Column reversals |
| --- | ---: | ---: |
| Unrelated to the two faults | 99.02% | 97.33% |
| Reverses one of the two faults | 11.20% | 6.97% |

Each network contributes seven omissions to the first row and two to the second. Those observations are dependent. This comparison measures the cost of a missing repair in this setup. It cannot tell us how often the full benchmark lacks a good proposal.

## How the experiment works

**Targets.** Following the [synthetic test fixture](../tests/test_harness.py), each randomly initialized [MnistMLP](../src/benchtheweights/models.py) with hidden width 32 labels its own random images. We select two of nine groups of six weight columns uniformly without replacement. Four groups belong to the middle layer and five to the last. We flip signs or reverse the column order within each chosen group. Applying the same operation twice restores the original weights. Any pair changes at most 384 of 26,506 parameters.

**Observations.** We evaluate the damaged model and nine individual edits on 64 examples. With damaged logits $z_0$ and single-edit logits $z_i$ and $z_j$, the additive baseline predicts $\hat z_{ij}=z_i+z_j-z_0$. Each pair becomes one token with 21 features summarizing these logits, the observed predictions, development labels and whether the edits span layers. The ranker never sees the target weights or the correct edit IDs at inference.

**Training.** We generate 4,096 sign-flip episodes and train each ranker for five epochs with AdamW and full backpropagation. Cross-entropy rewards identifying the injected pair among 36 choices. The MLP scores each token independently. The two-head transformer attends across all pairs with a shared block $T_\theta$. One variant uses [Pethick's logarithmic input injection](https://arxiv.org/pdf/2611.31513) with the initial token embeddings $u$ and $h_0=u$.

$$
h_{k+1}=\beta_k u+(1-\beta_k)T_\theta(h_k), \qquad \beta_k=1/\log(k+3).
$$

We test this update empirically. We have no guarantee that the learned block is nonexpansive. All models are frozen for evaluation. We test on new networks with sign flips, then reuse those networks, locations and inputs with column reversals, an operation absent from training.

**Selection and confirmation.** The shortlist methods use one baseline, nine single edits, four joint edits and one paired confirmation. We select the best screening accuracy across all evaluated choices, breaking ties by a fixed index that puts no change first. We confirm only the winner on 128 disjoint examples and revert unless its paired gain exceeds twice the standard error. The final score uses 512 separate examples.

**Accounting.** The simulator precomputes all counterfactuals for offline replay. The request counts reflect what each policy can observe in one episode. They exclude offline training and data generation. This pilot runs outside Harbor and makes no claim of official benchmark eligibility.

## Next experiment

Start with the structural edits in [R74](../zo-baseline/autoresearch/rounds/00074.md). On held-out architectures, build a list of compatible edits from the damaged network and diagnostic examples. Three diagnostic reads, nine singles, 36 pairs and one disjoint confirmation fit in 49 requests. Measure how often the list contains a successful combination and how often the ranker finds it. Include intact controls and new fault families. For three interacting faults, six candidates allow all six singles, 15 pairs and 20 triples within 41 screens.
