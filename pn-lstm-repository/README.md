# PN-LSTM: Petri-net-constrained LSTM for predictive process monitoring

Code and per-run results for the paper *Petri-Net-Constrained LSTM for Predictive Process Monitoring* (Samson O. Adigun).

A workflow net is discovered from the training log with the Inductive Miner, every running case is replayed on it with a silent-transition-aware token game, and the resulting marking and enabled-activity set are used three ways: as extra LSTM inputs (PN-LSTM), as a hard mask on the LSTM's output, and as the state of a marking-conditioned stochastic predictor (SPN-state) mixed with the LSTM through a validation-tuned weight.

## Contents

| Path | What it is |
|---|---|
| `pnreplay.py` | Net discovery (PM4Py Inductive Miner) and τ-aware prefix replay: marking, enabled set, deviation count per prefix |
| `experiment.py` | Trains and evaluates all models for one log: LSTM, LSTM+mask, PN-LSTM, PN-LSTM+mask, SPN-state, LSTM+SPN, PN-LSTM+SPN; five seeds, seed ensembles, McNemar tests |
| `analyse.py` | Aggregates the JSON results into the paper's tables (`all_runs.csv`, `nets.csv`, `mcnemar.csv`, `main_table.csv`, `ensembles.csv`, `ablation.csv`) |
| `drift.py` | Train–test drift statistics (Table 5) |
| `download_data.sh` | Fetches the four public event logs |
| `run_all.sh` | Reproduces every run in the paper |
| `results/`, `results_env_*/` | Per-run JSON results and aggregated tables as reported in the paper |
| `results_drift.json` | Drift statistics as reported |
| `logs/` | Run logs |

## Data

The four logs (Helpdesk, BPI 2012 W, BPI 2012 W without repeats, Environmental Permit) are the preprocessed public versions released with Tax et al. (2017) in the [ProcessSequencePrediction repository](https://github.com/verenich/ProcessSequencePrediction). Run `./download_data.sh` to place them in `data/`.

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./download_data.sh
./run_all.sh
```

The paper's runs used Python 3.13, PyTorch on CPU (one thread per process) and PM4Py 2.7 on a two-core machine. Expect a few hours in total; Environmental Permit is the slowest log, at roughly 30–50 minutes per discovery threshold.

A single log can be run on its own:

```bash
python experiment.py data/helpdesk.csv results --seeds 5 --noises 0.0,0.1,0.2,0.4
python analyse.py results
```

Options of `experiment.py`: `--seeds` (default 5), `--noises` (Inductive Miner noise thresholds, default `0.0,0.1,0.2,0.4`), `--epochs` (maximum, default 100), `--hidden` (LSTM units, default 100), `--pm_sample` (test cases sampled for PM4Py fitness and precision, 0 = all) and `--check_timeout` (seconds allowed per PM4Py quality check).

## Protocol in brief

Chronological split by case start time: first two thirds for training (last 20% of those for validation and early stopping), last third for testing. Nets are discovered on training cases only. Metrics are computed over every prefix of every test case, including the END prediction. The SPN-state predictor is estimated on the fitting cases only, so the validation cases that tune the mixture weight stay unseen.

## License

MIT (see `LICENSE`). If you use this code, please cite the paper (see `CITATION.cff`).
