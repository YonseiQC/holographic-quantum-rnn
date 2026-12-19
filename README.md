# Holographic Quantum Recurrent Neural Network
Paper: [arXiv:2612.18058](https://arxiv.org/abs/2612.18058)

(1) SnP500 Prediction (2) Power Demand Prediction (3) Digit Generation

## Data
All CSV files are in `data/` (copied from github.com/w-jiwonchoi/HQRNN_dataset); no script downloads data.

| file | used by |
|---|---|
| `model_1_snp.csv`, `model_1_bitcoin.csv` | daily opening prices, time-series model (`Config(model=1, asset=...)`) and baselines |
| `snp500_prediction.csv`, `bitcoin_prediction.csv` | published HQRNN price paths read by `experiments/Time_Series_Prediction/exps.py` |
| `model_2_power.csv` | power demand model (not in the paper) |
| `model_3_digit.csv` | 7x7 binary digits 0 and 1, 984 images (536 zeros, 448 ones). This CSV is the dataset of record; it was made earlier from 28x28 drawings (4x4 mean, threshold 0.5, rule-based clean-up, blank images dropped) and that step is not part of this repository |

## Paper settings
- `train.py`: model 1 trains with exact output probabilities and teacher forcing, model 3 autoregressively.
- `experiments/memory/`: time separability (Sec. III D, Fig. 3), the original `scaling_experiment.py` (memory-driven HQRNN vs. a Reg.H-reset control) and `plot_memory_fig.py` for the figure.
- `hqrnn_hw_experiment.py --only 3 --hardware --backend ibm_pittsburgh`: hardware run of Sec. IV E / App. C;
  `experiments/Digit_Generation/hardware/plot_hw_figures.py RUN_DIR` draws Figs. 6 and 7 from its output.

## Reproducing the published numbers with the original code

`reproduction/legacy/` holds the code and checkpoints that produced the published tables, kept apart from the
code above. Open `reproduction/legacy/HQRNN_legacy_reproduction.ipynb` in Colab and run it top to
bottom; see `reproduction/legacy/README.md` for what it reproduces and what is missing.
`reproduction/table3_runs/` holds the original run folders of the two Table III HQRNN predictions and a retraining script.
