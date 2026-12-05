# EventFlow · AI2210

Classical models, GRU/LSTM, and Transformer models share the data and evaluation protocol. The repository also includes event-generation analysis and the team report source.

## Run on your computer

The deep-model workflow has been verified with Python 3.12. Run commands from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-deep.txt
python -m pip install -e .
```

Use `.venv\Scripts\Activate.ps1` on Windows PowerShell. If importing LightGBM on macOS reports that `libomp.dylib` is missing and Homebrew is installed, run `brew install libomp`.

Extract the three original course CSV files directly into `data/raw/`, or pass `--data /path/to/extracted/AI2210_EventFlow_Dataset`. For example, with the original ZIP one folder above this repo:

```bash
unzip -j ../AI2210_EventFlow_Dataset.zip '*/eventflow_*.csv' -d data/raw
python -m eventflow.run develop --data data/raw --jobs 4 --out results/reproduction/classical
python scripts/report_assets.py --results results/reproduction/classical \
  --report results/reproduction/classical_report_assets
```

The development command reads only `eventflow_train.csv`. Use an unused output
folder for each reproduction: classical development appends experiment-log rows
and rewrites result files in its output folder. The commands above preserve the
recorded results and report assets. `--quick` uses a smaller tuning search and is
not a reproduction of the full experiment. The `prepare` stage generates only
the shared manifests and class order.

Before training, run the unit tests:

```bash
python -m pytest tests -q
```

Keep the environment and project files locally available. If using a cloud-synced
folder, an environment outside that folder avoids relying on cloud file retrieval
when importing dependencies.

## What runs

| Stage | Inputs and outputs |
| --- | --- |
| Shared split | Fixed seed 2210. Split 80/20 by machine. Sample up to 12 fitting cutoffs and eight validation cutoffs per machine. A history must have at least 90 observed events and a subsequent target. |
| EDA | `results/eda/` contains fitting-only class frequencies, length and gap summaries, missingness, transition probabilities, sensor correlations and consecutive changes. |
| Baselines | Uniform probabilities, a smoothed previous-event transition table, and a current-row logistic regression adapted from the course notebook. All use the shared cutoffs. |
| Feature experiments | Tune LightGBM with training-only early stopping. Compare individual feature drops, adding back the categorical event pair, four versus twelve fit cutoffs, and two calibration methods. Report paired intervals over machines. |
| Error analysis | Compare log loss and accuracy by class and prefix length. Inspect confusion counts, 25 largest per-example losses, and confidence versus accuracy by bin. |
| Report | `report/main.tex` is the main Overleaf file. The asset script regenerates the data paragraph, figure and classical tables from local results. |

The v2 manifest keeps the original machine assignments and cutoffs. It adds seven cutoffs per validation machine. The generation manifest is unchanged. The 5,200 training machines are partitioned for the classical model into 4,160 fitting, 520 early-stopping and 520 calibration machines. The tuning grid covers 7, 15 and 31 leaves, `min_child_samples` of 100 or 220 and L2 of 2 or 10 at a learning rate of 0.04. The inner stopping set chooses the configuration and its best iteration. Tuning evaluates up to 600 rounds with patience of 20 and logs the rounds evaluated and whether patience triggered. The separate calibration set selects raw probabilities, temperature scaling or a blend with its smoothed class prior. The shared validation set is used for scoring and comparisons in this pipeline.

Feature and cutoff-count ablations hold the selected tree settings and boosting rounds fixed. Removing historical sensor summaries leaves current sensor values in place. Tuning and final prediction exclude the event pair and keep the six individual lags. Only the pair add-back variant restores the pair. Paired 95% percentile intervals use 5,000 machine resamples of the per-cutoff log-loss difference against the same raw full model. Negative differences favor the variant. Each interval is conditional on the fitted models and does not correct for multiple comparisons.

## Reproduce the deep models

`run_gru.sh` reproduces only the final GRU. Tuning, ablations and the
Transformer/generation study are separate: follow the explicit commands in
[the GRU guide](docs/gru_model.md#how-to-run) and
[the Transformer guide](docs/transformer_generation.md#reproducible-experiment-commands).
Committed result folders document the original experiments. The final GRU,
selected Transformer, and event-only generator checkpoints are included; other
tuning and ablation checkpoints must be recreated for full reproduction. The guides train without `--resume` into unused
`results/reproduction/deep/` and `results/reproduction/transformer/`, with checkpoints
under `models/reproduction/`. Both read the shared protocol from `results/`.
They use `--data ..` for CSV files in the parent folder; if using `data/raw/` as
above, replace every `--data ..` with `--data data/raw`.

Run GRU tuning before the Transformer comparison, which needs its new validation
predictions. The comparison uses recorded LightGBM probabilities by default;
substitute newly reproduced LightGBM probabilities if available. Generation,
diagnostics, and report assets use the fresh Transformer paths throughout.
See the guides for resume limitations and separate output paths for figures.


For an initial execution check with data in `data/raw/`:

```bash
python -m eventflow.train_transformer smoke --data data/raw
```

Smoke outputs are not reportable experiments. Follow the guides for full tuning,
ablations, generator training, sampling, diagnostics, and figures. The original
predictive comparison uses the same 10,400 validation cutoffs for all three model
families. See [the shared protocol](docs/shared_protocol.md) for partitions,
class order, and prediction alignment. GRU analysis additionally reads test-prefix
lengths for a supplementary length-reweighting analysis, never test labels.

The classical log retains earlier v1 and v2 experiments. The reported classical
results use the latest v2 batch (pair-free features, 600-round tuning cap),
summarized in `results/latest_experiments.csv`. Deep models and the event-only
generator have separate logs. Use the selected configurations and result tables
below to identify the reported runs; not every historical log row is a final
result.

## Final predictive model and test result

The team's final predictive model is **`gru_h128_2layers`**, a GRU with 128 hidden
units and two layers. Its configuration and selection metrics are in
[the selected-GRU record](results/deep/selected_gru.json). Its calibrated shared-
validation log loss is **1.4521598768**. The final test evaluation is recorded as
**1.4778159134628348** on **900 sequences** in
[the test score](results/final_test_score_gru_h128_2layers.json), corresponding to
[the GRU test predictions](results/deep/test_predictions_gru_h128_2layers.csv).
Validation and test scores describe different data and must be reported separately.

Model development and selection use training-derived partitions. The official
test labels are reserved for final evaluation, not tuning. The event-only
Transformer remains the model used for the separate generation study; it need
not be the winning predictive model.

The original final GRU checkpoint is included at
[`models/gru_h128_2layers.pt`](models/gru_h128_2layers.pt). After installing both
`requirements.txt` and `requirements-deep.txt`, run from the repository root:

```bash
bash run_gru.sh
# Optional: retrain the fixed selected configuration, without test scoring.
MODE=retrain bash run_gru.sh
# If the CSVs are in the parent folder:
DATA=.. bash run_gru.sh
```

The default mode runs all unit tests, predicts with the committed checkpoint,
checks 900 unique IDs and 14 valid class probabilities, compares against the
recorded predictions (maximum absolute difference at most `1e-5`), and verifies
the recorded test score. It needs test events and labels in `data/raw/`;
retraining needs train and test events, but does not read test labels.
Each invocation creates a unique directory under `results/reproduction/`;
retraining also reserves a fresh directory under `models/reproduction/`.
Recorded results are never overwritten. Retraining reports validation-loss and
prediction differences as informational comparisons, without replacing the
reported score. `DEVICE` controls training only; prediction uses CPU. `THREADS`
defaults to 4; `SKIP_TESTS=1` skips tests when deliberately requested.
See [the GRU guide](docs/gru_model.md#how-to-run) for optional analysis commands.
`train_deep predict` loads a checkpoint; it does not refit on all training machines.

The original selected Transformer and event-only generator checkpoints are included
at `models/transformer/transformer_h128.pt` and
`models/transformer/generator_event_only.pt`. The selected Transformer's validation
predictions and the original `rollouts.jsonl` and `rollouts.npz` are also included.
See [using the recorded Transformer artifacts](docs/transformer_generation.md#use-the-recorded-artifacts-without-retraining)
for analysis without retraining. GRU remains the final predictive model.

The named GRU score file records the model, configuration path, prediction path,
and prediction-file SHA-256. Preserve it as the record of the original evaluation.
A rerun may produce small numerical differences across hardware. No additional
model selection should be based on the official test result. The scoring command
writes `final_test_score_<name>.json` under `--out`. With `--predictions`, the name
comes from the prediction filename after removing the `test_predictions_` prefix;
without it, the name is `classical`. Scoring the same named predictions again in
the original output directory would overwrite the recorded score file. No new
test evaluation is needed to reproduce predictions or compare their values.

## Results and analysis files

| Evidence | Recorded files | Reproduction entry point |
| --- | --- | --- |
| Shared protocol | [Protocol](docs/shared_protocol.md), [classes](results/classes.json), [prefixes](results/prefix_manifest.csv), [inner split](results/classical_inner_split.csv) | `eventflow.run prepare` |
| Classical experiments and ablations | [Full log](results/experiments.csv), [latest batch](results/latest_experiments.csv), [ablations](results/ablations.csv) | `eventflow.run develop`; `scripts/report_assets.py` |
| GRU search, ablations, and errors | [Log](results/deep/experiments_gru.csv), [tuning](results/deep/tuning_gru.csv), [ablations](results/deep/ablations_gru.csv), [error analysis](results/deep/selected_errors/) | [GRU guide](docs/gru_model.md#how-to-run); `scripts/deep_report_assets.py` |
| Transformer search and ablations | [Log](results/transformer/experiments_transformer.csv), [tuning](results/transformer/tuning_transformer.csv), [ablations](results/transformer/ablations_transformer_h128.csv) | [Transformer guide](docs/transformer_generation.md#reproducible-experiment-commands) |
| Three-model validation comparison | [Comparison table](results/transformer/comparison_transformer_h128.csv) | `eventflow.train_transformer compare` with each model's validation predictions |
| Generator training and diagnostics | [Training log](results/transformer/generator_training/experiments_transformer.csv), [summary](results/transformer/generation/summary.json), [additional diagnostics](results/transformer/generation/supplemental_analysis.json) | Generator training, generation, and analysis commands in the Transformer guide |
| Transformer figures and rollout examples | [Report assets](results/transformer/report_assets/), [examples](results/transformer/report_assets/representative_examples.json) | `scripts/transformer_report_assets.py` with fresh input/output paths |
| Final GRU test result | [Predictions](results/deep/test_predictions_gru_h128_2layers.csv), [score](results/final_test_score_gru_h128_2layers.json) | Final GRU prediction procedure described above |

The selected Transformer validation predictions and full original rollout files
are available in a fresh checkout. Prediction/logit files for the other Transformer
tuning runs and ablations are not included; the full training commands recreate
them. Summary tables alone cannot replace these inputs when recomputing ablations.

## Verification status

- The revised `run_gru.sh` was tested on a clean export of committed files at
  `ab344a2` with only the script, README and GRU-guide edits applied, using the
  existing local Python 3.12 / PyTorch 2.8.0 environment and separately supplied
  course data (not a new dependency installation). All 23 unit tests passed.
  Checkpoint mode reproduced the saved probabilities exactly and test loss
  `1.4778159135`; a second run without training data also passed and used a
  different output directory. Invalid probabilities/IDs and invalid modes were
  rejected in targeted checks. A full CPU retrain completed 22 epochs with
  validation loss `1.45154678` versus recorded `1.45215988`, exported valid
  predictions, and did not score test labels. Recorded artifacts were unchanged.

- All 23 unit tests passed on an export of the committed files at `25fb375`, using
  the Python 3.12 local environment.
- Transformer tuning, ablations, event-only generator training, sampling, and
  analysis were rerun in a separate local working copy. Displayed predictive and
  generation metrics matched the recorded results at the reported precision.

## Report and submission

The report source is [report/main.tex](report/main.tex); see
[report instructions](report/README.md). For Overleaf, upload the contents of
`report/` with `main.tex` at the project root, together with the final report assets.