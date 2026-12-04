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
    check_intervention_gate.py check_specialist_context.py; do
  python3 -B "harnesses/autoresearch/$check" || exit
done
python3 -m pytest -q tests/test_codex_launcher.py
```

Run the exact packaged R81 wrapper against a mock oracle with `python3 -B harnesses/autoresearch/check_btw42_shared_episode.py /path/to/frozen-r81.pyz`. This check needs NumPy and the immutable R81 archive, but no GPU or task data.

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
| `BTW_PUBLISH_REMOTE` | Explicit Git remote for the optional report publisher. It is not needed for authoring or scoring. |

Use the existing operator-provisioned baseline and wave plans. Keep the 0/4 GPU lease and the incumbent checks intact. The signed evaluator fingerprints its runtime, so verify a new installation before reusing any signed cache. The optional live check and pilot refuse to run on a paused campaign. They write isolated results, not production decisions.
