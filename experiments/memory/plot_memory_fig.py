#!/usr/bin/env python3
"""Plot the memory-task loss and accuracy figure from scaling_results/ CSVs.

usage: python plot_memory_fig.py [--src scaling_results] [--n 4] [--out DIR]
"""

# --- 1. Settings ---
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LABEL = {"memory": "HQRNN", "control": "QFFC"}
COLOR = {"memory": "tab:blue", "control": "tab:orange"}
STEP_COLOR = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 15, "axes.labelsize": 12,
    "axes.grid": True, "grid.alpha": 0.3,
    "legend.fontsize": 10,
})


# --- 2. Plot ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="scaling_results")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(args.src, "figures")
    os.makedirs(out, exist_ok=True)

    ep = pd.read_csv(os.path.join(args.src, "all_epoch_metrics.csv"))
    st = pd.read_csv(os.path.join(args.src, "all_step_metrics.csv"))
    ep, st = ep[ep.n == args.n], st[(st.n == args.n) & (st.model == "memory")]

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6.4, 8.6))

    # (a) loss
    for model in ("memory", "control"):
        s = ep[ep.model == model].sort_values("epoch")
        ax_a.plot(s.epoch, s.loss, color=COLOR[model], lw=1.6, label=LABEL[model])
    ax_a.axhline(ep.control_floor.iloc[0], color="k", lw=1.1, ls="--",
                 label="log T (memoryless optimum)")
    ax_a.set_yscale("log")
    ax_a.set_xlabel("epoch")
    ax_a.set_ylabel("NLL per step")
    ax_a.set_title("Loss")
    ax_a.legend(loc="center right", frameon=False)

    # (b) memory accuracy with 1 - p(target) inset
    steps = sorted(st.step.unique())
    for t in steps:
        s = st[st.step == t].sort_values("epoch")
        ax_b.plot(s.epoch, s.p_target, color=STEP_COLOR[t % 4], lw=1.6,
                  label="t = {} {}".format(t, s.target_bits.iloc[0]))
    ax_b.set_xlabel("epoch")
    ax_b.set_ylabel("p(target)")
    ax_b.set_ylim(-0.03, 1.05)
    ax_b.set_title("Memory Accuracy")
    ax_b.legend(loc="lower right", ncol=2, frameon=True)

    ins = ax_b.inset_axes([0.42, 0.33, 0.52, 0.42])
    for t in steps:
        s = st[st.step == t].sort_values("epoch")
        # 1 - p underflows in float32, so sum the other outcome probabilities
        ins.plot(s.epoch, s.p_others_mean * (2 ** args.n - 1), color=STEP_COLOR[t % 4], lw=1.1)
    ins.set_yscale("log")
    ins.set_ylabel("1 − p(target)", fontsize=9)
    ins.tick_params(labelsize=8)

    fig.tight_layout(h_pad=2.0)
    for ext in ("png", "pdf"):
        p = os.path.join(out, "memory_fig_vertical." + ext)
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print("  ", p)


if __name__ == "__main__":
    main()
