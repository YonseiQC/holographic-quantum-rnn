# Legacy reproduction (original code + original checkpoints)

This folder reproduces the published numbers with the code and checkpoints that produced them.
It does not use the code in the repository root. Run
`HQRNN_legacy_reproduction.ipynb` in Colab from top to bottom.

| Folder | Source | What it is |
|---|---|---|
| `hqrnn/`, `train.py` | original repository | the original package (depth from the checkpoint config, R_z label gates, original hidden-state update `psi.reshape(2**n_H, 2**n_D)[:, idx]`) |
| `digit/exps.py` | original `experiments/Digit_Generation/exps.py` | Table I and II evaluation |
| `digit/checkpoints/` | original repository | `HQRNN.pkl`, `ablation/*.pkl` (4), `comparison/<model>/best.pkl` (6), `comparison/CNN.pkl` |
| `digit/reference/` | original repository | the published `results.csv` files |
| `digit/retrain_legacy.py` | new helper | retrains one checkpoint with the settings stored inside it |
| `timeseries/exps.py` | original `experiments/Time_Series_Prediction/exps.py` | Table III from the prediction CSVs |
| `timeseries/reference/` | Drive `tongsub/0504exp`, `tongsub/model1exp` | metric CSVs computed at the time |

Changes to the original files are listed in a block at the top of each changed file: local data and checkpoint paths, an
environment override for the number of samples, native training switched off by default (it has no saved
checkpoint and only feeds `kde_stack_native.png`), and two compatibility shims (`scipy.linalg.sqrtm` without
`disp` for scipy >= 1.16, `AutoReg` without `old_names` for statsmodels >= 0.15). The data CSVs are the
copies in the repository's `data/`.

## Checked here (CPU, jax 0.5.3, pennylane 0.42.3)

- Table III: every Return, Sharpe, MDD, DA and IC value for S&P 500 and Bitcoin matches the metric CSVs from the
  time to within 1e-13.
- Table I, classical rows at 5000 samples per digit: CNN Acc, BFD, Uniqueness and Novelty match `results.csv`
  exactly, so the generated samples are identical. Hamming diversity and Recall draw random subsets from
  NumPy's global random stream, whose order depended on the original thread pool, so they move slightly between
  runs (Hamming within 0.2 points). Recall over 8 seeds: NADE 65.9-73.4, PixelRNN 32.8-35.2, PixelCNN 6.6-9.3,
  CVAE 85.5-89.6, RBM 64.1-71.4, which covers the published values; MADE gives 54.7-57.1 and does not reach the
  published 31.7.
- Ours and the four ablations: the full pipeline ran with 30 samples per digit. The 5000-sample run (about 1.5 h on
  CPU) has not been run here, so those rows are not yet confirmed against `results.csv`.
- `retrain_legacy.py` builds the stored configuration (depth 8, 469 parameters) and starts training, but one
  training step needs about 19 GB of accelerator memory, so it ran out of memory on a 15 GB machine. Use a large
  GPU runtime.

## Not available

- Table III HQRNN runs: the original run folders (config, checkpoints, loss log, prediction CSVs) are in
  `reproduction/table3_runs/` (see its README).
  - Bitcoin (ours1): 22 January sweep, `lr_init/bitcoin_lrinit0.001_seed8/Q6D1_B64_hd29862d4`, seed 8 (the sweep
    table's "seed 18" joins the digits of "0.001" and "8"), learning_rate_init 0.001, first Fight end at epoch 675.
    `run0122.py` gives the same hash d29862d4 (and 22171910, df2957b0 for the crude oil files).
  - S&P 500 (ours2): `mmdexp3/exp11_Scheduler_MMD/use_complex_scheduler_True_seed_5/Q6D1_B64_hb35cfedd` of 7 November
    2025, seed 5, learning_rate_init 0.01, second Fight end at epoch 795 (`SnP500_prediction_epoch_795_fight_end_epoch_795.csv`
    was renamed to `snp500_prediction.csv`). `model1re2.py` on top of the original model-1 defaults gives hash b35cfedd.
    A later rerun on the same server with the same hash (`runs/model/1/reproduction/exp11_scheduler_true_seed5_reproduction`)
    gave a different prediction.
  - Both runs share sigma 2.0, lambda 0.75, k 15, resolution exponent 6, batch 64, 1000 epochs; Table IV lists
    sigma 3.0, eta_0 0.01 and nu 10 for the time series.
  - The sweep's total return for the Bitcoin run (149.79%) is long/short; Table III's (80.39%) is long or cash. Both come
    from the same CSV and give the same MDD (-13.35%).
  - Exact retraining on the original GPU server: see `reproduction/table3_runs/README.md`.
  - "Ours1/Ours2" is not one checkpoint type: Bitcoin Ours1 is a Fight end and Ours2 the best checkpoint of the same config with seed 4;
    crude oil Ours1 is `..._epoch_final_eval_final` (lr_init 0.01, seed 6) and Ours2 `..._epoch_best_eval_best`
    (batch 256, seed 3).
- Fig. 3: the original code is in `experiments/memory/` (see its README), but the results CSVs of the original
  run are not, so the figure can only be redrawn after a new run. The notebook's section 4 runs a short check
  by default.
- No hardware (ibm_pittsburgh) run records were found.

Training settings stored in the checkpoints (all depth 8, 7+7 qubits, seq_len 7, batch 32, lr 0.1, max 20000
epochs, fight decay 0.005, weight decay 0, clip 1e-4, soft collapse, autoregressive):

| Checkpoint | saved epoch | loss | mmd_lambda | mmd_k | FFF |
|---|---|---|---|---|---|
| HQRNN | 10833 | MMD | 0.5 | 15 | on |
| noGapMatching | 12086 | MMD | 0.0 | 15 | on |
| noMMD | 5672 | NLL | 0.5 | 15 | on |
| noFFF | 19651 | MMD | 0.5 | 15 | off (cosine) |
| noAdaptiveWeighting | 12064 | MMD | 0.5 | 0 | on |
