# Native versus ShinkaEvolve controller pilot

This is opt-in and never updates the production shortlist, round ledger, or signed incumbent. ShinkaEvolve 0.0.8 chooses and proposes mutations through its documented Headless command hook. The bridge sends both arms through the same isolated native Codex author and uses the same trusted BenchTheWeights program to freeze, run, and score their outputs. Shinka programs contain only frozen receipt IDs. The bridge never imports those programs. Only the ordinary isolated solver runner executes authored Python.

From the prepared runner directory, use the dedicated environment. The scheduler smoke uses a pinned parent archive and the existing frozen Wave 12 panel. The standalone fixture test does not require either.

```sh
uv venv --python /usr/bin/python3 .shinka-pilot-venv
uv pip install --python .shinka-pilot-venv/bin/python --index-url https://pypi.org/simple shinka-evolve==0.0.8
.shinka-pilot-venv/bin/python -B check_controller_pilot.py
.shinka-pilot-venv/bin/python -B controller_pilot.py run --smoke --name scheduler-check --proposals 2 --author-seconds 30
```

The smoke runs the actual Shinka scheduler with synthetic scores and no model calls or GPUs. It is not research evidence.

Custom installs can set `BTW_RUNNER_DIR`, `BTW_PROJECT_DIR`, `BTW_WORKSPACE_DIR`, `BTW_EVALUATOR_DIR`, `BTW_CUDA_ENV`, `BTW_CODEX_BIN`, and `BTW_SANDBOX_BIN`. The launcher forwards these settings to the Shinka child and to the development evaluator subprocesses.

After explicitly resuming autoresearch, run an identical-budget three-proposal comparison with a unique run name.

```sh
.shinka-pilot-venv/bin/python -B controller_pilot.py run --name r81-native-vs-shinka --proposals 3 --author-seconds 600
```

The plan is frozen before authoring. Both arms start from R81, use the same GPT-6.2 Sol effort, attempt limit, per-author time allowance, frozen seven-domain development panel and disjoint development-only corruptions on ELECTRA and MobileNetV3. Both get intact controls, the same 49-call maximum and the existing local 0/4 GPU lease. The archive hash, evaluator fingerprint and development split are checked. No scorer uses the official signed-test split. Lack of a complete verifier record is a failed/incomplete trial, not a tie.

Read `overnight/controller-pilots/<name>/report.json` to compare author attempts, distinct scored source hashes, distinct verified scored edit hashes, author labels, fresh paired wins without an intact regression, and GPU lease-hours per win. Different labels do not turn the same source or scored patch into extra evidence. Only score calls that can be matched to the declared edit digest get credit. Fresh pilot calls record that digest in the trusted evaluator log. Older development cache entries can prove a terminal edit only when the authenticated final patch was scored and no later edit action intervened. Missing evidence does not prove that a repair was untested.

A zero-win arm reports no ratio. Shinka optimizes the seven-domain score. A live pilot does not run while the campaign pause marker is present, and smoke scores must never be used to choose a controller.
