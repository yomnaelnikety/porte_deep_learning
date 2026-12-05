#!/usr/bin/env bash
# Reproduce only the selected GRU. Run with the README environment active.
# MODE=checkpoint (default): verify committed predictions and recorded test score.
# MODE=retrain: retrain the fixed config; compare validation, never rescore test.
# DATA=data/raw DEVICE=auto THREADS=4 SKIP_TESTS=0
# DEVICE controls training only: train_deep predict currently always uses CPU.
# Each invocation reserves new output directories; recorded artifacts are read-only.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA="${DATA:-data/raw}"
MODE="${MODE:-checkpoint}"
DEVICE="${DEVICE:-auto}"
THREADS="${THREADS:-4}"
RUN=gru_h128_2layers
case "$MODE" in checkpoint|retrain) ;; *) echo 'MODE must be checkpoint or retrain' >&2; exit 1;; esac
case "$THREADS" in ''|*[!0-9]*|0) echo 'THREADS must be a positive integer' >&2; exit 1;; esac
require_file() { [ -f "$1" ] || { echo "Missing required file: $1" >&2; exit 1; }; }
require_file "$DATA/eventflow_test.csv"
require_file results/classes.json
require_file "results/deep/test_predictions_$RUN.csv"
if [ "$MODE" = checkpoint ]; then
  require_file "$DATA/eventflow_test_labels.csv"
  require_file "models/$RUN.pt"
  require_file "results/final_test_score_$RUN.json"
else
  require_file "$DATA/eventflow_train.csv"
  require_file results/prefix_manifest.csv
  require_file results/classical_inner_split.csv
  require_file results/deep/selected_gru.json
fi
python -c 'import torch, eventflow.train_deep; print("torch", torch.__version__)' || {
  echo 'Install requirements.txt and requirements-deep.txt in the active environment.' >&2
  exit 1
}
mkdir -p results/reproduction models/reproduction
OUT=$(mktemp -d "results/reproduction/final_gru_${MODE}.XXXXXX")
MODELS=models
if [ "$MODE" = retrain ]; then
  MODELS=$(mktemp -d "models/reproduction/final_gru_retrain.XXXXXX")
fi
LOGS="$OUT/logs"
mkdir "$LOGS"
echo "Results: $OUT | Checkpoints: $MODELS"
step() { local name=$1; shift; echo "=== $name"; "$@" 2>&1 | tee "$LOGS/$name.log"; }
if [ "${SKIP_TESTS:-0}" != 1 ]; then
  step 1_tests python -m pytest tests -q
fi
if [ "$MODE" = retrain ]; then
  # Explicit fixed configuration, including fields added for the shared trainer.
  CONFIG='{"cell":"gru","hidden":128,"layers":2,"dropout":0.2,"lr":0.002,"weight_decay":0.0001,"batch_size":64,"max_epochs":40,"patience":4,"context":0,"tail":32,"use_time":true,"use_sensors":true,"use_context":true,"relative":false,"event_dim":32,"context_dim":8,"seed":2210,"heads":4,"ff_multiplier":4,"event_only":false,"eval_batch_size":256}'
  step 2_train python -m eventflow.train_deep train --data "$DATA" --results results \
    --run "$RUN" --config "$CONFIG" --out "$OUT" --models "$MODELS" --device "$DEVICE" --threads "$THREADS"
  step 2_validation python - "$OUT" <<'PY'
import json, math, sys
from pathlib import Path
out = Path(sys.argv[1])
new = json.loads((out / 'runs/gru_h128_2layers/metrics.json').read_text())
old = json.loads(Path('results/deep/selected_gru.json').read_text())['metrics']
a, b = old['validation_log_loss'], new['validation_log_loss']
if not math.isfinite(b):
    raise SystemExit('Non-finite validation loss')
print(f'Validation loss: recorded={a:.8f}, reproduced={b:.8f}, delta={b-a:+.8f}')
print('Informational comparison: training can vary across hardware; no test-based selection.')
(out / 'validation_comparison.json').write_text(json.dumps(dict(recorded=a, reproduced=b, delta=b-a), indent=2))
PY
fi
step 3_predict python -m eventflow.train_deep predict --data "$DATA" --run "$RUN" \
  --models "$MODELS" --out "$OUT" --device cpu --threads "$THREADS"
step 4_compare python - "$OUT" "$MODE" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
out, mode = Path(sys.argv[1]), sys.argv[2]
classes = json.loads(Path('results/classes.json').read_text())
cols = ['p__' + c for c in classes]
if len(cols) != 14 or len(set(cols)) != 14:
    raise SystemExit('Expected 14 unique classes')
def load(path):
    df = pd.read_csv(path)
    if set(df.columns) != {'sequence_id', *cols} or len(df.columns) != 15:
        raise SystemExit(f'Unexpected prediction columns: {path}')
    if len(df) != 900 or df.sequence_id.isna().any() or not df.sequence_id.is_unique:
        raise SystemExit(f'Expected 900 unique non-missing IDs: {path}')
    values = df[cols].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise SystemExit(f'Invalid probabilities: {path}')
    if not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-6):
        raise SystemExit(f'Probability rows do not sum to one: {path}')
    return df.set_index('sequence_id')[cols]
name = 'test_predictions_gru_h128_2layers.csv'
a, b = load(Path('results/deep') / name), load(out / name)
if set(a.index) != set(b.index):
    raise SystemExit('Prediction ID sets differ')
diff = float(np.abs(a.to_numpy() - b.loc[a.index].to_numpy()).max())
print(f'Max absolute probability difference: {diff:.9g}')
(out / 'prediction_comparison.json').write_text(json.dumps(dict(mode=mode, n=900, max_abs_difference=diff), indent=2))
if mode == 'checkpoint' and diff > 1e-5:
    raise SystemExit('Checkpoint difference exceeds 1e-5; investigate environment and artifacts before changing tolerance')
if mode == 'retrain':
    print('Difference is informational for retraining. Probability validity checked; test labels not read.')
PY
if [ "$MODE" = checkpoint ]; then
  cp results/classes.json "$OUT/classes.json"
  step 5_score python -m eventflow.run score --data "$DATA" --out "$OUT" \
    --predictions "$OUT/test_predictions_$RUN.csv"
  step 5_verify_score python - "$OUT" <<'PY'
import json, math, sys
from pathlib import Path
name = 'final_test_score_gru_h128_2layers.json'
old = json.loads((Path('results') / name).read_text())
new = json.loads((Path(sys.argv[1]) / name).read_text())
a, b = old['log_loss'], new['log_loss']
print(f'Test loss: reproduced={b:.10f}, recorded={a:.10f}')
if new['n'] != 900 or not math.isfinite(b) or abs(a-b) >= 5e-4:
    raise SystemExit('Reproduced score does not match the recorded result')
PY
fi
echo "Done. Outputs and logs: $OUT"
