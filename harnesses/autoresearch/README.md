# BenchTheWeights autoresearch harness

This is the source for the native Codex author, the campaign supervisor, and the optional ShinkaEvolve comparison. Generated scores and round reports live separately in [research/autoresearch](../../research/autoresearch/README.md).

- **Authoring.** `author_native.py` opens a fresh detached Git worktree at the frozen parent capsule. Codex returns a structured development proposal and Python feature module. The supervisor packages it with an exact parent fallback, then binds the selected receipt and archive digest before staging either output. An interrupted checkpoint resumes the same receipt. Codex is not inside the scored solver.
- **Campaign.** `btw42_campaign.py` and `native_research.py` define three authoring lanes, the rotating seven-domain screen, separate specialist checks, and the shortlist that can select no broad finalist. The supervisor uses the existing 49-call evaluator and only changes the signed incumbent after the prescribed full-suite verification. Every development row is identity-checked. A flat screen advances only with evidence of a distinct scored edit or a changed evaluator outcome. The scheduled rejection audit is separate. Targeted specialist cases rotate, and replicated candidates get a paired intact development control outside the representative panel.
- **Comparison.** `controller_pilot.py` runs the optional native-versus-ShinkaEvolve pilot with the same sampler, solver budget, comparator and GPU lease. See the [pilot runbook](controller-pilot.md). The pilot does not promote a solver.

## Offline checks

From the repository root, run the tests without a Codex account, model files or GPUs.

```sh
for check in check_author_native.py check_native_campaign.py check_controller_pilot.py \
    check_btw42_activation.py check_btw42_behavior.py check_btw42_campaign.py \
    check_btw42_rotation.py check_btw42_screen.py check_btw42_wave.py check_fresh_admission.py \
    check_intervention_gate.py check_specialist_context.py check_batch_completion.py check_publish_retry.py; do
  python3 -B "harnesses/autoresearch/$check" || exit
done
python3 -m pytest -q tests/test_codex_launcher.py
```

Run the packaged R81 wrapper against a mock oracle with `python3 -B harnesses/autoresearch/check_btw42_shared_episode.py research/autoresearch/checkpoints/00081/solver.pyz`. This check uses NumPy and the frozen archive.

Run `python3 -B harnesses/autoresearch/check_native_live_control.py` to exercise the task-05 launcher and its restart checks with a simulated evaluator and the frozen R81 archive.

Run `python3 -B harnesses/autoresearch/check_live_failure_fixtures.py` with NumPy to verify the [sanitized R308 and R311 regressions](live-failure-repros.md). The fixture reproduces the original list-indexing exception, checks the packager on the failing source and two corrected variants, and checks the exact rejected citation against its canonical URL.

With the CPU runtime and test dependencies installed, the following check runs frozen R81 and a linear-head repair through the public backend, forward CLI and verifier. The fixture supplies a synthetic classification task with swapped output rows and a paired intact network. The probe selects its proposal using development examples. The test measures both solver seeds on held-out examples and keeps its results outside the campaign ledger.

```sh
PYTHONPATH=src python -m pytest -q -s tests/check_autoresearch_positive_control.py
```

On a prepared Hebbian evaluator, run the same frozen child against R81 on task-05 (ResNet-18/CIFAR-10) with the command below. It uses seed 1, the common reserved development examples, the campaign GPU lease and a shared limit of 49 calls per solver. The isolated report records both recoveries, call counts and whether the nominated edit was scored and retained. Reuse the check name to resume.

```sh
python3 -B harnesses/autoresearch/check_native_live.py r81-linear-head-task05 --linear-head-control
```

Add `--while-paused` to the linear-head command to run this bounded comparison with the campaign stopped. The worker checks the pause marker and acquires the same GPU lease.

New native waves give authors the previous seven-task development results by mechanism and rotate the independent proposal across the seven domains. The intake records its development focus before the panel draw. Each domain cycles through all its tasks. A specialist earns a composition follow-up when the nominated edit matches both the scored and final patch on two development cases and the intact control passes.

## Native hints and the R81 quadratic study

Run `btw-autoresearch hint '…'` to address the next unallocated round. The native worker saves the text under `operator_guidance` in that round’s `study-plan.json`. The author receipt records its UTF-8 SHA-256 and the full prompt digest. A retry reuses the frozen assignment. A queued hint, an authored proposal, and a scored intervention are three separate events.

The quadratic development check selects two R81 coordinates using existing localization evidence before screening. It fits a two-dimensional quadratic from seven points, including the mixed curvature, then tries up to five lengths along its regularized Newton direction. Cached edits reuse the original scores. An episode needs two eligible coordinates, time and twelve available screen calls after reserving confirmation. R81 supplies the final paired confirmation and the 49-call ceiling.

From the repo root, the offline check builds the same archive twice and exercises the search and its fallback.

```sh
python3 harnesses/autoresearch/check_quadratic_candidate.py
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
| `BTW_EVAL_TMPDIR` | Private evaluator scratch on a filesystem with room for activations. Defaults to `~/.cache/btw-eval`. Choose a short path for the oracle socket. |
| `BTW_PUBLISH_REMOTE` | Explicit Git remote for the optional report publisher. It is not needed for authoring or scoring. |

For a prepared evaluator, apply `harnesses/autoresearch/common-development-edit-evidence.patch` from its repository root. The patch records a digest of the active edit on each successful charged evaluation of edited weights. Validate it with the evaluator Python environment and `check_development_edit_evidence.py /path/to/evaluator/baselines/zo/evaluation/run_common.py`. Use the resulting development runtime fingerprint for both comparison arms. Earlier logs only support attribution when their terminal edit can be independently verified.

Use the existing operator-provisioned baseline and wave plans. Keep the 0/4 GPU lease and the incumbent checks intact. The signed evaluator fingerprints its runtime, so verify a new installation before reusing any signed cache. The live author and controller pilot require an active campaign. The bounded linear-head check supports explicit paused operation and writes an isolated report.
