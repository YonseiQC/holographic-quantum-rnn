# Checkpoints

The trained checkpoints are not shipped with this code.  The original ones (`reproduction/legacy/digit/checkpoints/`) were trained with earlier code
(depth 8 instead of 7, R_z instead of R_y label gates, transposed hidden-state update, 453-parameter MADE/NADE),
so they do not match this code or the paper.  `experiments/Digit_Generation/exps.py` therefore needs:

| file | how to make it |
|---|---|
| `HQRNN.pkl` (required) | `train.py` with `"model": 3` (paper settings: depth 7, autoregressive, Gap-Matching MMD, FFF, ACW); copy `runs/model/3/.../ckpt/best.pkl` here |
| `ablation/noGapMatching.pkl` | as above with `config.loss_cfg.mmd_lambda = 0.0` |
| `ablation/noMMD.pkl` | as above with `"loss_function": "nll"` |
| `ablation/noFFF.pkl` | as above with `config.scheduler_toggle_cfg.use_complex_scheduler = False` |
| `ablation/noAdaptiveWeighting.pkl` | as above with `config.loss_cfg.adaptive_weighting = False` |

The ablation checkpoints are optional (missing ones are skipped).  The six classical baselines are trained by
`exps.py` itself when `comparison/<model>/best.pkl` is missing.  `comparison/CNN.pkl`, the classifier used for
the CNN accuracy metric, is kept.

`comparison/results.csv` and `ablation/results.csv` are the numbers of Tables I and II as produced with the old
checkpoints; they cannot be regenerated with this code until the models above are retrained.
