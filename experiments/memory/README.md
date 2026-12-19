# Time separability experiment (paper Sec. III D, Fig. 3)

The original code of the experiment.

| File | What it does |
|---|---|
| `scaling_experiment.py` | Trains the memory-driven HQRNN (`memory`) and the memoryless control (`control`) for n = n_D = n_H = T (default n = 4, 5, 6, 7) and writes every metric per epoch to `scaling_results/` |
| `plot_memory_fig.py` | Draws Fig. 3 ((a) NLL per step against log T, (b) p(target) per step with the 1 - p(target) inset) from `scaling_results/all_epoch_metrics.csv` and `all_step_metrics.csv` |
| `plot_scaling.py` | Diagnostic figures from the same CSVs |
| `memory_results.png` | The figure that was in the repository before |

Fig. 3 uses n = 4:

    python scaling_experiment.py run --n 4          # depth found automatically, 5000 epochs (cosine), seed 42
    python plot_memory_fig.py --src scaling_results --n 4

The results CSVs of the original run are not in the repository, so redrawing Fig. 3 needs a new run
(or the original `scaling_results/` folder).

Differences from the paper's description, as the code stands:
- Single-qubit gates are RX·RZ·RX Euler rotations on every qubit, not U3; both reach any single-qubit
  rotation. There is no encoding layer because the input of Reg.D is |0...0> at every step.
- The control ("QFFC" in the figure) keeps Reg.H and its couplings but resets Reg.H to |0...0> at every
  step, rather than being a circuit with data qubits only. Both are memoryless, so both are bounded by
  log T; the control has the same parameters as the HQRNN.
- The depth is chosen at run time (largest depth that fits the memory and a 3 h time budget, capped at
  2048) and recorded in `scaling_results/summary.csv`; the paper does not state the depth.
- `verify` compares against a PennyLane module `model.py` (with `configure`, `sequence_loss`,
  `teacher_forced_trace`) that is not in the repository, so that command does not run here.
- `run_h100.sh`, mentioned in the docstring, is not in the repository.
