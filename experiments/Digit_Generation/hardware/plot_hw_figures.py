"""Plot Figs. 6 and 7 from the output directory of `hqrnn_hw_experiment.py --only 3`.

usage: python experiments/Digit_Generation/hardware/plot_hw_figures.py RUN_DIR
"""
# --- 1. Settings ---
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SIM_RESULTS = HERE.parent / "comparison" / "results.csv"
MODE_COLOURS = {"find": "royalblue", "fight": "darkorange", "flee": "seagreen"}
SHADE = {"fight": "#ffd8a8", "flee": "#b2dfc4"}
# (history column, results.csv column, title, higher is better)
METRICS = [
    ("loss", None, "MMD loss", False),
    ("raw_CNN_Acc", "CNN Acc (%)", "CNN Acc (%)", True),
    ("raw_BFD", "BFD down", "BFD", False),
    ("raw_HammingDiv", "Hamming Div (%)", "Hamming Div (%)", True),
    ("raw_Uniqueness", "Uniqueness (%)", "Uniqueness (%)", True),
    ("raw_Novelty", "Novelty (%)", "Novelty (%)", True),
    ("raw_Recall", ("Coverage (%)", "Recall (%)"), "Coverage (%)", True),
    ("raw_HMean", ("H-Mean", "H-Mean(R,N)"), "H-Mean", True),
]


# --- 2. Fig. 6 ---
def shade_modes(ax, epochs, modes):
    start = 0
    for i in range(1, len(modes) + 1):
        if i == len(modes) or modes[i] != modes[start]:
            if modes[start] in SHADE:
                ax.axvspan(epochs[start], epochs[i - 1] + 1, color=SHADE[modes[start]], alpha=0.6, lw=0)
            start = i


def fig6(run: Path, out: Path):
    h = pd.read_csv(run / "model3" / "fff_history.csv")
    ep, loss, lr, mode = h["epoch"].to_numpy(), h["loss"].to_numpy(), h["lr"].to_numpy(), h["mode"].to_numpy()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for ax in (a1, a2):
        shade_modes(ax, ep, mode)
    a1.plot(ep, loss, color="firebrick", alpha=0.3, lw=0.6)
    a1.plot(ep, pd.Series(loss).rolling(50, min_periods=1).mean(), color="firebrick", lw=2, label="loss (50-epoch mean)")
    a1.plot(ep, np.minimum.accumulate(loss), color="k", ls="--", lw=1, label="best so far")
    a1.set_title("MMD loss", loc="left", fontweight="bold")
    a1.grid(alpha=0.3)
    a2.plot(ep, lr, color="0.3", lw=0.8)
    for m, c in MODE_COLOURS.items():
        sel = mode == m
        a2.scatter(ep[sel], lr[sel], s=4, color=c, label=m.upper())
    a2.set_yscale("log")
    a2.set_title("Learning rate (log)", loc="left", fontweight="bold")
    a2.set_xlabel("epoch")
    a2.grid(alpha=0.3)
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out, dpi=150)
    plt.close(fig)


# --- 3. Fig. 7 ---
def _sim_value(sim, col):
    if sim is None or col is None:
        return None
    for c in (col if isinstance(col, tuple) else (col,)):
        if c in sim.index:
            return float(sim[c])
    return None


def fig7(run: Path, out: Path):
    m = pd.read_csv(run / "model3" / "metrics_history.csv")
    sim = pd.read_csv(SIM_RESULTS, index_col=0).loc["Ours"] if SIM_RESULTS.exists() else None
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
    for ax, (col, sim_col, title, up) in zip(axes.flat, METRICS):
        if col in m.columns:
            ax.plot(m["epoch"], m[col], color="firebrick", alpha=0.3, lw=0.8)
            ax.plot(m["epoch"], m[col].rolling(5, min_periods=1).mean(), color="firebrick", lw=2)
        ref = _sim_value(sim, sim_col)
        if ref is not None:
            ax.axhline(ref, color="k", ls="--", lw=1.2)
        ax.set_title(f"{title} {'↑' if up else '↓'}", loc="left", fontweight="bold")
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    fig.legend([plt.Line2D([], [], color="firebrick", lw=2), plt.Line2D([], [], color="k", ls="--")],
               ["ibm_pittsburgh, depth 1", "simulation, depth 7"], loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out, dpi=150)
    plt.close(fig)


# --- 4. Main ---
if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run_dir = Path(sys.argv[1])
    fig6(run_dir, run_dir / "hardware_loss_lr_mode.png")
    fig7(run_dir, run_dir / "hardware_metrics.png")
    print("wrote", run_dir / "hardware_loss_lr_mode.png", "and", run_dir / "hardware_metrics.png")
