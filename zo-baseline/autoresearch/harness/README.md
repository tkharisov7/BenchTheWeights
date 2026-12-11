# BenchTheWeights autoresearch harness

This is the source for the native Codex and Antigravity authors, the campaign supervisor, and the optional ShinkaEvolve comparison. Generated scores and round reports live separately in [the campaign ledger](../README.md).

## Run the baseline with the official evaluator

BenchTheWeights uses Harbor for scripted solvers and LLM agents alike. This adapter uploads the [frozen baseline archive](../checkpoints/baseline) to the ordinary solver container and selects its `direct` mode. The mode proposes structural matches from weights and development activations, then uses one paired development comparison to decide whether to keep the combined edit. All model executions use the stock `forward` command. The backend signs the edits and the separate verifier scores them on its hidden examples. [Frozen method](../checkpoints/baseline/source/solve.py) · [Upstream solver rules](../../../src/benchtheweights/prompts/solver.md#rules)

Prepare a base task with the [upstream instructions](../../../README.md#running-a-problem). From the repository root, run one seed on that task with Harbor 0.18.0 and Docker.

```sh
PYTHONPATH=zo-baseline/autoresearch/harness harbor run \
  -p tasks/hb-004 --agent harbor_agent:DirectRepairAgent \
  --agent-kwarg seed=1 --n-attempts 1 -o jobs/zo-direct-seed-1
```

For a paper-comparable result, freeze the same solver for all 42 tasks and run two complete seeds (`seed=1` and `seed=2`). Use the published CPU tasks, 25 minutes of active time, 50 forward passes and a 3% parameter-edit limit. Report mean recovery and the share of tasks reaching 75% recovery for each seed, including abstentions and negative recoveries. Disclose which released tasks informed development. Harbor writes each trial’s measurements to `verifier/metrics.json`. [Published evaluation protocol](https://arxiv.org/html/2611.37936v1#S3)

The archive ledger records the campaign’s own 49-pass evaluations. Round 81 estimates numerical slopes from scores at perturbed weights and takes a step using those slopes. The published rules prohibit finite-difference gradients, so its campaign recovery belongs in the research results. The Harbor command above runs the earlier structural method. [Round 81 implementation](../checkpoints/00081/source/round_00081_symps_zo.py) · [Campaign ledger](../README.md)

## Campaign harness

- **Authoring.** `author_native.py` opens a fresh detached Git worktree at the frozen parent capsule. The selected author returns a structured development proposal and Python feature module. The supervisor packages it with an exact parent fallback, then binds the selected receipt and archive digest before staging either output. An interrupted checkpoint resumes the same receipt. Gemini uses the installed `agy` model catalog to resolve Gemini 4 Neon (XHigh), requests `xhigh` effort, and expands the pinned `/autoresearch` skill. Its selected receipt binds the responding model, conversation, proposal and solver archive. Both engines use the same wave plan and scorer.
- **Campaign.** `btw42_campaign.py` and `native_research.py` define three authoring lanes, the rotating seven-domain screen, separate specialist checks, and the shortlist that can select no broad finalist. The supervisor uses the existing 49-call evaluator and only changes the signed incumbent after the prescribed full-suite verification. Every development row is identity-checked. A flat screen advances only with evidence of a distinct scored edit or a changed evaluator outcome. The runner pauses a frozen wave when it cannot verify its scorer, roster, controls, or panel. Restoring the same inputs resumes its existing checkpoints. The scheduled rejection audit is separate. Targeted specialist cases rotate, and replicated candidates get a paired intact development control outside the representative panel.
- **Comparison.** `controller_pilot.py` runs the optional native-versus-ShinkaEvolve pilot with the same sampler, solver budget, comparator and GPU lease. See the [pilot runbook](controller-pilot.md). The pilot does not promote a solver.

## Offline checks

From the repository root, run the tests without a Codex account, model files or GPUs.

```sh
for check in check_author_native.py check_native_campaign.py check_gemini_campaign.py check_controller_pilot.py \
    check_btw42_activation.py check_btw42_behavior.py check_btw42_campaign.py \
    check_btw42_rotation.py check_btw42_screen.py check_btw42_wave.py check_wave_runtime.py check_fresh_admission.py \
    check_intervention_gate.py check_specialist_context.py check_batch_completion.py check_publish_retry.py; do
  python3 -B "zo-baseline/autoresearch/harness/$check" || exit
done
```

Run the packaged R81 wrapper against a mock oracle with `python3 -B zo-baseline/autoresearch/harness/check_btw42_shared_episode.py zo-baseline/autoresearch/checkpoints/00081/solver.pyz`. This check uses NumPy and the frozen archive.

Run `python3 -B zo-baseline/autoresearch/harness/check_native_live_control.py` to exercise the task-05 launcher and its restart checks with a simulated evaluator and the frozen R81 archive.

Run `python3 -B zo-baseline/autoresearch/harness/check_live_failure_fixtures.py` with NumPy to verify the [sanitized R308 and R311 regressions](live-failure-repros.md). The fixture reproduces the original list-indexing exception, checks the packager on the failing source and two corrected variants, and checks the exact rejected citation against its canonical URL.

With the CPU runtime and test dependencies installed, the following check runs frozen R81 and a linear-head repair through the public backend, forward CLI and verifier. The fixture supplies a synthetic classification task with swapped output rows and a paired intact network. The probe selects its proposal using development examples. The test measures both solver seeds on held-out examples and keeps its results outside the campaign ledger.

```sh
mkdir -p -m 700 "$HOME/.btw-tmp"
TMPDIR="$HOME/.btw-tmp" PYTHONPATH=src:tests python -m pytest -q -s zo-baseline/autoresearch/harness/check_autoresearch_positive_control.py
```

On a prepared Hebbian evaluator, run the same frozen child against R81 on task-05 (ResNet-18/CIFAR-10) with the command below. It uses seed 1, the common reserved development examples, the campaign GPU lease and a shared limit of 49 calls per solver. The isolated report records both recoveries, call counts and whether the nominated edit was scored and retained. Reuse the check name to resume.

```sh
python3 -B zo-baseline/autoresearch/harness/check_native_live.py r81-linear-head-task05 --linear-head-control
```

Add `--while-paused` to the linear-head command to run this bounded comparison with the campaign stopped. The worker checks the pause marker and acquires the same GPU lease.

New native waves give authors the previous seven-task development results by mechanism and rotate the independent proposal across the seven domains. The intake records its development focus before the panel draw. Each domain cycles through all its tasks. A specialist earns a composition follow-up when the nominated edit matches both the scored and final patch on two development cases and the intact control passes.

## Native hints and the R81 quadratic study

Run `btw-autoresearch hint '…'` to address the next unallocated round. The native worker saves the text under `operator_guidance` in that round’s `study-plan.json`. The author receipt records its UTF-8 SHA-256 and the full prompt digest. A retry reuses the frozen assignment. A queued hint, an authored proposal, and a scored intervention are three separate events.

The quadratic development check selects two R81 coordinates using existing localization evidence before screening. It fits a two-dimensional quadratic from seven points, including the mixed curvature, then tries up to five lengths along its regularized Newton direction. Cached edits reuse the original scores. An episode needs two eligible coordinates, time and twelve available screen calls after reserving confirmation. R81 supplies the final paired confirmation and the 49-call ceiling.

From the repo root, the offline check builds the same archive twice and exercises the search and its fallback.

```sh
python3 zo-baseline/autoresearch/harness/check_quadratic_candidate.py
```

On the prepared Hebbian runner, the bounded replay compares frozen R81 and its child on EnCodec (task 20), DeBERTa (task 17), an insufficient-budget episode (task 08), and an intact task 17 control. The development pairs use the same reserved examples, solver seed 1 and budget. The machine-local report stores each final edit digest, paired recovery, charged calls, branch and confirmation. These cases are targeted diagnostics. The separate signed 42-task, two-seed evaluation determines the incumbent.

The frozen development child was `8dc4c8dd04dd1201379d5dd22e37a75c20cacba94f86c8ad300cacede9e57e7f` and the evaluator identity was `764b368afeb66f9a03e08ea49cecba644960ac73392d5cad1a0d43a576e3a980`. The following results were measured on 5 December 2026.

| Development case | R81 recovery | Quadratic recovery | Paired change | Charged calls, R81 → child |
| --- | ---: | ---: | ---: | ---: |
| EnCodec (20) | 23.4200% | 17.1460% | -6.2740 pp | 23 → 22 |
| DeBERTa (17) | 0.0000% | 0.0000% | +0.0000 pp | 39 → 44 |
| Low-budget fallback (08) | 12.3874% | 12.3874% | +0.0000 pp | 49 → 49 |

Both EnCodec edits passed final confirmation. Damaged DeBERTa rejected both edits. The low-budget case produced identical charged requests, final edit, confirmation and score. On intact DeBERTa, both arms retained 89.0625% native accuracy with zero edited parameters (36 versus 40 calls). No solve changed. These results closed the diagnostic without a signed submission. The operator queued the measured losses with the guidance for R320.

The version 2 diagnostic (`quadratic_candidate.py --version 2`) nominates the highest-scoring point that clears R81’s uncertainty guard at the final screen-call count. The default version reproduces the original pilot archive. The regression and the four historical outcomes are documented in the [debugging notes](live-failure-repros.md#quadratic-screen-winner).

## Operator setup

The supervisor is intended for a **prepared isolated evaluator**, not a fresh checkout by itself. The evaluator, fetched weights and data, signed cache, capsule history, machine-local service units, credentials and run state are not distributed here. The legacy MCP authoring deployment is not bundled. Keep the evaluator and signed scorer separate from the author worktree. Do not overwrite a running installation with this checkout.

Set the paths for your installation before launching any worker.

| Setting | Purpose |
| --- | --- |
| `BTW_RUNNER_DIR` | Private deployment directory containing the harness, profile and operator-created state. Defaults to this source directory. |
| `BTW_PROJECT_DIR` | BenchTheWeights project directory with the trusted reference assets and local runtime dependencies. |
| `BTW_WORKSPACE_DIR` | Research worktree and capsule Git history. The author looks up the parent through an immutable `archive-<sha256>` tag. |
| `BTW_EVALUATOR_DIR` | Existing isolated evaluator checkout and its approved task cache. |
| `BTW_CUDA_ENV` | Trusted Python environment used by the evaluator. |
| `BTW_CODEX_BIN` | Installed Codex CLI. |
| `BTW_SANDBOX_BIN` | Installed solver isolation launcher. |
| `BTW_EVAL_TMPDIR` | Private evaluator scratch under the account home on a filesystem with room for activations. Defaults to `~/.cache/btw-eval`. Choose a short path for the oracle socket. |
| `BTW_PUBLISH_REMOTE` | Explicit Git remote for the optional report publisher. It is not needed for authoring or scoring. |
| `BTW_PUBLISH_BRANCH` | Branch on that remote containing this layout and its ledger. Defaults to `autoresearch`. |

For a prepared evaluator, apply `zo-baseline/autoresearch/harness/common-development-edit-evidence.patch` from its repository root. The patch records a digest of the active edit on each successful charged evaluation of edited weights. Validate it with the evaluator Python environment and `check_development_edit_evidence.py /path/to/evaluator/baselines/zo/evaluation/run_common.py`. Use the resulting development runtime fingerprint for both comparison arms. Earlier logs only support attribution when their terminal edit can be independently verified.

On a prepared evaluator, apply the [Whisper prediction cache patch](whisper-original-eval.patch) from its root with `git apply /path/to/harness/whisper-original-eval.patch`. Task 19 reuses the original model’s last prediction for the same ordered development examples within one episode. Every successful request still costs one forward pass. Edited predictions and verification use the usual decoder and batch size. Run `PYTHONPATH=src python -m pytest -q /path/to/harness/test_whisper_original_eval.py` in the evaluator environment. The engine change produces a new scoring runtime identity. A separate RTX 4090 replay with batch size 12 changed 12 of the 48 arrays returned by R81’s first four layer reads. The campaign uses batch size 6. Full R81 development episodes on that shared GPU took 2269 to 1136 seconds and 2225 to 1151 seconds on solver seeds 1 and 2, respectively. Every returned array, all 49 charged forwards per seed, the final patch and held-out scores matched the previous engine.

For variable-length audio, apply the [channel statistics patch](ragged-channel-stats.patch) to the evaluator at a wave boundary. Each channel uses the number of observations that contain it. From the patched evaluator checkout, run `PYTHONPATH=src python -m pytest -q /path/to/harness/test_ragged_channel_stats.py` and let the next wave compute fresh controls under its new runtime fingerprint. The [round 366–380 audit](live-failure-repros.md#rounds-366-to-380) records the original failure and replay.

A fresh BTW42 campaign uses GPU 0. To use additional available GPUs, explicitly select their physical indices, for example `btw-autoresearch start --gpus 0,2,4`. A continuous run saves that selection. Each selected GPU evaluates one independent task and seed at a time from the existing queue. All selected GPUs must match the model, driver, compute capability and memory of reference GPU 4. GPU 4 supplies reference metadata and runs trials only when selected.

Use the existing operator-provisioned baseline and wave plans. The signed evaluator fingerprints its runtime, so verify a new installation before reusing any signed cache. The live author and controller pilot require an active campaign. The bounded linear-head check supports explicit paused operation and writes an isolated report.

## Integrate a completed wave

Keep the write-up in `zo-baseline/README.md` on `main`. The publisher updates the ledger and round pages in `zo-baseline/autoresearch/` on `autoresearch`. After a wave you want to include is published, merge that branch into `main` from the fork checkout.

```sh
git fetch origin
git switch main
git merge origin/autoresearch
git push origin main
```

## R391–R394 diagnostics

The archived R391, R392, and R393 candidates have separate CPU checks and patches. Supply the original solver archives identified by the hashes in the round reports. The checks verify those hashes and do not require benchmark data. Use `--output` with a new path under your home directory to build a diagnostic archive.

```sh
python -B check_r391.py "$R391_ARCHIVE"
python -B check_r392_head.py "$R392_ARCHIVE"
python -B check_r393_maximum.py "$R393_ARCHIVE"
```

- **R391** groups bias vectors and observed activations by their own shapes and applies indices only to the tensor that produced them. The patched task 20 CPU replay cleared the three failures and reached stage-two screening before its four-minute limit.
- **R392** requires the candidate's terminal head to reconstruct the observed logits on both splits. Tasks 08 and 09 finished CPU development replays. Task 41 passed an eight-forward smoke check after the candidate fell back to R81.
- **R393** applies the numeric floor after the pairwise maximum on both input and output statistics.
- **R394** spent two forwards before abstaining. A [matched CPU replay](probe-cost-replay.md) reproduced its final patch using those reads alone and measured a 0.37314 percentage-point drop in task 30 held-out accuracy relative to R81.

Before a signed evaluation, the supervisor now runs the candidate on public development data for tasks 08, 20, and 41. A recognized candidate NumPy error completes the attempt as an error and skips retries. Unclassified failures keep the existing retry path. Verify the new runtime at a wave boundary before deploying this change.

## Fork host tools

The fork uses private scratch under `~/.btw-tmp` for local tests, launchers and task builds. The kernel uses a relative Unix socket address, so the full path to the account home can exceed the socket length limit. A socket requested outside the home gets a stable name inside the private scratch directory. An unusable scratch directory stops startup. Container images set their temporary directories inside the container user's home. The builders check the home-scratch label before reusing cached images. Run `scripts/build_images.sh` and regenerate any previously built container tasks to use these defaults.

The [optional Codex launcher patch](fork-host-tools.patch) adds per-trial completion and metrics checks. To run those checks, apply the patch in a disposable checkout of this fork.

```sh
patch=zo-baseline/autoresearch/harness/fork-host-tools.patch
git apply --check "$patch" && git apply "$patch"
. scripts/home-scratch.sh
PYTHONPATH=src python -m pytest -q tests/test_codex_launcher.py
```
