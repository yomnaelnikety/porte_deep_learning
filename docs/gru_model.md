# Sequence loader and recurrent model (GRU)

Builds on the shared data and evaluation protocol (`docs/shared_protocol.md`) without changing it.

## Files

| File | What it does |
| --- | --- |
| `src/eventflow/seq_data.py` | Turns event logs into per-step arrays. Fits vocabularies and normalization on fitting machines only. Builds training batches and evaluation windows. Only needs numpy and pandas. |
| `src/eventflow/deep_models.py` | `EventSequenceModel`: embeddings, then a linear layer with ReLU, then a GRU or LSTM, then 14 logits per step. |
| `src/eventflow/train_deep.py` | Commands: `smoke`, `train`, `tune`, `ablate`, `compare`, `predict`. Also handles temperature scaling and the experiment log. |
| `tests/test_seq_data.py` | Leakage and alignment checks on a synthetic log. |
| `scripts/deep_report_assets.py` | Builds the GRU tables and learning curve for the report. |
| `report/sections/02b_gru.tex`, `04b_gru_results.tex` | Report text for the model and its results. |
| `requirements-deep.txt` | PyTorch and pytest. |
| `models/` | Includes the original final GRU checkpoint; other checkpoint availability is controlled by `models/.gitignore`. |

Outputs go to `results/deep/`. That includes `experiments_gru.csv`, which uses the same columns as the classical experiment log, plus `tuning_gru.csv`, `ablations_gru.csv`, `selected_gru.json`, `selected_errors/` and one folder per run under `runs/`.

## How to run

From the repository root, after creating the virtual environment as described in
the main README:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-deep.txt
python -m pip install -e .
python -m pytest tests -q
# Small pipeline check; use an unused smoke checkpoint directory.
python -m eventflow.train_deep smoke --data .. --results results \
  --models models/reproduction/gru_smoke
# Seven configurations; selection uses early-stop loss.
python -m eventflow.train_deep tune --data .. --results results \
  --out results/reproduction/deep --models models/reproduction/deep
python -m eventflow.train_deep ablate --data .. --results results \
  --out results/reproduction/deep --models models/reproduction/deep
# Newly trained GRU versus recorded LightGBM predictions.
python -m eventflow.train_deep compare --data .. --results results \
  --out results/reproduction/deep --models models/reproduction/deep \
  --other results/validation_predictions.csv
python scripts/deep_report_assets.py --deep results/reproduction/deep \
  --report results/reproduction/gru_report_assets
```

`--data ..` reads the course CSV files from the parent directory; change this
argument in every command if they live elsewhere. GRU tuning's selected-model
analysis also reads test prefix lengths for its supplementary reweighting
analysis, but does not read test labels. `--results results` retains the shared
protocol. New results go to `results/reproduction/deep/` and checkpoints to
`models/reproduction/deep/`; the committed `results/deep/` remains the record of
the original experiments. Use unused roots for each fresh reproduction. The
report export also uses a separate directory to preserve the original tables.

Use these explicit commands for fresh-checkout reproduction. The existing
`run_gru.sh` uses the original output paths and `--resume`, so it is not a
fresh-checkout reproduction entry point.

Do not use `--resume` on the first run. For a partially completed search, it skips
completed runs rather than restoring interrupted epochs. Only use it with the
same paths and configuration when checkpoints, metrics, validation logits and
predictions from those completed runs are still present. The GRU resume path
checks metrics only, so it cannot establish that all required artifacts exist.
If a run was interrupted before completion, use fresh roots and restart.
Use `--device cuda` on a GPU. `--quick` runs only three tuning configurations and
is not a reproduction of the full seven-configuration search.

The selected GRU validation predictions are written to
`results/reproduction/deep/selected_errors/validation_predictions.csv`. The
[Transformer guide](transformer_generation.md#reproducible-experiment-commands)
uses this path for the three-model comparison. To compare a newly trained
LightGBM, replace `--other` with its validation prediction file using the same
shared protocol.

**Final test predictions and score (GRU `gru_h128_2layers`)**

The reported test score is in `results/final_test_score_gru_h128_2layers.json`. It was
computed once from `results/deep/test_predictions_gru_h128_2layers.csv` (SHA-256 in the JSON
file). No new test evaluation is needed.

Option A: the original checkpoint is in `models/gru_h128_2layers.pt` (committed).

```bash
export PYTHONPATH="$(pwd)/src"   # or: python -m pip install -e .
mkdir -p demo_out
python -m eventflow.train_deep predict --data data/raw --run gru_h128_2layers --models models --out demo_out
python -c "import pandas as pd,numpy as np;a=pd.read_csv('results/deep/test_predictions_gru_h128_2layers.csv').set_index('sequence_id');b=pd.read_csv('demo_out/test_predictions_gru_h128_2layers.csv').set_index('sequence_id').loc[a.index];print('max abs diff',np.abs(a.values-b.values).max())"
```

Expect a maximum absolute difference below about 1e-6 (measured 2.2e-7 on a Mac). The file
hash can differ between machines because of tiny floating-point differences, so compare the
values, not the hash.

Option B: recreate the checkpoint (about 5 minutes on CPU). The selected model is the default
configuration with `layers: 2` (identical to `results/deep/selected_gru.json`).

```bash
python -m eventflow.train_deep train --data data/raw --results results --run gru_h128_2layers \
  --config '{"layers": 2}' \
  --out results/reproduction/final_gru --models models/reproduction/final_gru

python -m eventflow.train_deep predict --data data/raw --run gru_h128_2layers \
  --out results/reproduction/final_gru --models models/reproduction/final_gru
```

Check `results/reproduction/final_gru/runs/gru_h128_2layers/metrics.json`: validation log loss
about 1.4522, temperature about 1.010, best epoch 18. Small differences in the last decimals
are expected across hardware and PyTorch versions.

Do not rescore a recreated model and do not replace the reported score: the committed score
belongs to the original checkpoint. Always pass `--run gru_h128_2layers` to `predict`; without
it the run is taken from a newly generated `selected_gru.json`, which could name a different
configuration.

## Design and why

**Same protocol as the classical model.** Classes come from `results/classes.json`, cutoffs from `results/prefix_manifest.csv`, and roles from `results/classical_inner_split.csv`. The 4,160 fitting machines are used for gradient updates. The 520 early-stop machines choose the epoch and the configuration. The 520 calibration machines fit the temperature. The 1,300 validation machines (10,400 cutoffs) are used only for reporting, so the GRU and LightGBM numbers are directly comparable.

**Inputs at each step**

- Event class: a learned 32-dimensional embedding. Embeddings let similar events end up with similar vectors.
- Six categorical fields: 8-dimensional embeddings each. Severity is treated as a category. Values not seen in fitting map to id 0.
- `log1p` of the time gap: gaps are skewed (median 0.96, 95th percentile 2.93), and the log compresses the long tail. It is standardized afterwards.
- Position in the log, divided by 250.
- All 16 measurements, including the 4 telemetry channels, standardized with fitting-machine statistics. Missing values are set to 0, with a separate 0/1 flag.
- Optional machine-relative sensors: each value minus the running mean of that machine's own earlier values. This is causal, so it never uses future values. It is tested as an addition in the ablations.

**Why many-to-many training.** A GRU is causal, so the output at step t is the prediction for prefix length t+1. One pass over a machine therefore supervises every prefix length from 90 to 250, about 95 targets per machine, instead of 12 sampled cutoffs. The classical ablation found that going from 12 to 4 cutoffs cost +0.035, so more training prefixes help.

**Why no packing.** With right padding and a causal model, padding comes *after* the real events and cannot change their outputs. We read the output at the last real step (`last` in `prefix_batch`).

**Why GRU vs LSTM.** Both use gates, which avoid the vanishing gradients of a plain RNN over 250 steps. A GRU has update and reset gates and a single state. An LSTM has input, forget and output gates plus a cell state. The GRU has about 25% fewer recurrent parameters. The search tries both.

**Overfitting controls:** dropout, weight decay, early stopping on separate machines, gradient clipping, and a learning rate that halves when the early-stop loss stalls.

**Temperature scaling.** We minimize log loss of softmax(z / T) over a single number T on the calibration machines. T > 1 means the network was overconfident. The ranking of the logits is unchanged, so accuracy is unchanged too. Log loss punishes confident mistakes hard, so calibration can matter. For LightGBM, T was 0.995, a negligible change.

**Ablations:** remove time gaps, remove sensors, remove categorical context,
use only the last 16 or 64 events, add relative sensors, and remove temperature
scaling. Each variant changes one configuration setting, but short-context
variants also change training sampling, as described below. We also retrain the
same model with a different seed. Bootstrap intervals capture validation-machine
sampling variability conditional on the fitted models, not training randomness.
The additional seed is a sensitivity check; it does not establish a statistical
significance threshold or reliably estimate variability across training runs.

**Short-context limitation.** Training uses chunks with up to `context + tail`
inputs, where `tail` is 32, so later targets can see more than the nominal context.
Evaluation uses the specified context length. These variants also provide fewer
supervised targets per epoch than full-history training. Consequently, their
performance differences combine history length and training-sampling changes;
they do not isolate the effect of history length alone.

**Paired bootstrap.** This is the shared `MachineBootstrap` with the same seed. It resamples whole validation machines 5,000 times, keeping each machine's 8 cutoffs together, and takes the 2.5th and 97.5th percentiles of the mean loss difference.

**Length reweighting.** Validation cutoffs are shorter than test prefixes: 51% of validation cutoffs fall in 90–129, against 32% of test prefixes. `selected_errors/length_reweighting.json` reweights validation loss to the test length mix. This uses test prefix lengths only, never labels.

## Results (validation, 10,400 shared cutoffs)

| Model | Log loss |
| --- | --- |
| Uniform / previous-event / logistic regression | 2.639 / 1.771 / 1.723 |
| LightGBM | 1.519 |
| LSTM, 128 units | 1.454 |
| GRU, 128 units, 1 layer | 1.451 |
| **GRU, 128 units, 2 layers (selected by early-stop loss)** | **1.452** |
| Average of GRU and LightGBM | 1.459 |

- The GRU beats LightGBM by 0.067, 95% CI [0.059, 0.076].
- Averaging the two does not help.
- Reweighted to the test length mix, the GRU's loss is 1.446.

Ablations (change from the selected GRU; a different seed alone moves it by −0.005):

| Change | Δ log loss |
| --- | --- |
| Last 16 events only | **+0.068** (largest loss increase; sampling also changes) |
| Remove time gaps | +0.008 |
| Last 64 events only | +0.005 |
| Remove sensors | +0.004 (interval spans 0) |
| Remove categorical context | −0.005 |
| Add machine-relative sensors | +0.0004 |
| Temperature scaling | negligible change in validation log loss; fitted T ≈ 1.01 |

Weak spots: the rare classes CONTROL_ALERT, PRESSURE_WARNING and ROUTINE_CHECK are never ranked first, and the largest losses come from confident COOLING_FAULT predictions when SENSOR_RESET happened.

## Reusing the loader for the second deep model

You can reuse the loader directly:

```python
from eventflow.seq_data import Encoder, load_protocol
from eventflow.data import load_events
classes, manifest = load_protocol("results")
events = load_events("data/raw/eventflow_train.csv")
encoder = Encoder.fit(events, manifest.query("role == 'fit'").sequence_id.unique(), classes)
store = encoder.transform(events)
batch = store.train_batch(machines, store.columns(["position", "time", "sensor", "missing"]))
# batch["event"] [B,T], batch["context"] [B,T,6], batch["numeric"] [B,T,F], batch["target"] [B,T]
```

A Transformer needs a causal attention mask so that step t cannot see later steps, and the padding should be masked too. With that in place, the same many-to-many training and `prefix_batch` evaluation work unchanged. For generation, the event-plus-time inputs are `store.columns(["position", "time"])`, because measurements are not available for generated future steps.
