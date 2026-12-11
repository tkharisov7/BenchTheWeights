# Task 30 probe cost

On the frozen task 30 development split (410 support and 102 held-out examples), R394 spent two forwards on unedited diagnostic reads before declining to propose an edit. R81 and both variants ran on CPU with seed 1 and the same 49-forward cap.

| Archive | Held-out score | Forwards |
|---|---:|---:|
| R81 | 0.4763211343 | 49 |
| R394 | 0.4725897466 | 49 |
| Two reads then abstain | 0.4725897466 | 49 |

The diagnostic child returns immediately after the two original reads. It reproduces all 49 charged requests and the final patch of frozen R394. Both versions score 0.37314 percentage points below R81 on held-out examples. In the matching campaign reports this is a loss of about 2.24 percentage points of normalized recovery.

## Reproduce

Use a configured BenchTheWeights evaluator with the frozen task assets and the common-development entry point used by the autoresearch runner. Set absolute paths to that evaluator, its Python environment, this fork, and the two frozen solver archives.

```bash
evaluator=/path/to/configured/evaluator
python=/path/to/python
fork=/path/to/BenchTheWeights
checker="$fork/zo-baseline/autoresearch/harness/check_probe_cost_replay.py"
r81=/path/to/round-00081.pyz
r394=/path/to/round-00394.pyz

umask 077
. "$fork/scripts/home-scratch.sh" || exit 1
replay=$(mktemp -d "$TMPDIR/probe.XXXXXX") || exit 1
export TMPDIR="$replay" TMP="$replay" TEMP="$replay" TMUX_TMPDIR="$replay"
export BTW_CACHE="$evaluator/cache" PYTHONPATH="$evaluator/src" PYTHONDONTWRITEBYTECODE=1
export BTW_DEVICE=cpu CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 BTW_THREADS=2

"$python" -B - "$r81" "$r394" "$replay/abstain.pyz" <<'PY'
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import sys

r81, r394, diagnostic = map(Path, sys.argv[1:])
assert sha256(r81.read_bytes()).hexdigest() == "1008f949cbdaf25fedbc82f4c7a760a97d1cc4ca0c78ff160bfc35445ad0aa57"
assert sha256(r394.read_bytes()).hexdigest() == "d08bd33efdb84fc99006d5ed669c3cc318184036a42ebe614c1ce89e06bc3343"
feature = "_btw_feature_00394.py"
second_read = b'        orig_b = _spec_read(fit_b, "original", want_outputs=True)\n'
abstain = b'        result["reason"] = "diagnostic_two_reads_then_abstain"\n        return result\n'

with ZipFile(r394) as source, ZipFile(diagnostic, "x") as target:
    assert feature in source.namelist()
    for member in source.infolist():
        contents = source.read(member)
        if member.filename == feature:
            assert contents.count(second_read) == 1
            contents = contents.replace(second_read, second_read + abstain)
            compile(contents, feature, "exec")
        target.writestr(member, contents)
PY

cd "$evaluator"
for label in control frozen abstain; do
    case "$label" in
        control) archive=$r81 ;;
        frozen) archive=$r394 ;;
        abstain) archive=$replay/abstain.pyz ;;
    esac
    "$python" -B baselines/zo/evaluation/run_common.py task-30 \
        --common-development --development-only --method moment --seed 1 \
        --solver-archive "$archive" --out "$replay/$label"
done
"$python" -B "$checker" "$replay/control" "$replay/frozen" "$replay/abstain"
```

If the campaign's original R394 development trial is saved locally, pass its directory to the checker with `--archived` to also compare the opening requests against it. Patch digests are matched within the same replay because CPU and GPU can produce different floating-point values.
