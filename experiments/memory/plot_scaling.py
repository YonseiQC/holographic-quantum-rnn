#!/usr/bin/env python3
"""Plot diagnostic figures from the scaling_results/ CSVs only.

usage: python plot_scaling.py [--out scaling_results]
"""

# --- 1. Settings ---
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# fixed categorical colours: each step t and each n keeps one colour
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
MODEL_COLOR = {"memory": CAT[0], "control": CAT[1]}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.3, "font.size": 9, "legend.frameon": False,
})


# --- 2. Helpers ---
def panels(k):
    fig, axes = plt.subplots(1, k, figsize=(3.6 * k, 3.0), squeeze=False)
    return fig, axes[0]


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, name)
    fig.tight_layout()
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("  ", p)


# --- 3. Figures ---
def fig_loss(ep, figs):
    """Loss per epoch, memory vs control, one panel per n."""
    ns = sorted(ep.n.unique())
    fig, axes = panels(len(ns))
    for ax, n in zip(axes, ns):
        d = ep[ep.n == n]
        for model in ("memory", "control"):
            s = d[d.model == model]
            if len(s):
                ax.plot(s.epoch, s.loss, color=MODEL_COLOR[model], label=model)
        ax.axhline(d.control_floor.iloc[0], color=INK2, lw=0.9, ls="--",
                   label="log T (memoryless optimum)")
        ax.set_yscale("log")
        ax.set_title("{}+{} qubits, depth {}".format(n, n, int(d.depth.iloc[0])), fontsize=9)
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("NLL per step")
    axes[0].legend(fontsize=8)
    save(fig, figs, "01_loss_memory_vs_control.png")


def fig_step_series(st, figs, col, fname, ylabel, logy=False):
    """One line per step t of a per-step column for the memory model."""
    st = st[st.model == "memory"]
    ns = sorted(st.n.unique())
    fig, axes = panels(len(ns))
    for ax, n in zip(axes, ns):
        d = st[st.n == n]
        for t in sorted(d.step.unique()):
            s = d[d.step == t]
            ax.plot(s.epoch, s[col], color=CAT[t % len(CAT)],
                    label="t={} {}".format(t, s.target_bits.iloc[0]))
        if logy:
            ax.set_yscale("log")
        ax.set_title("{}+{} qubits (memory)".format(n, n), fontsize=9)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7, ncol=1 if n <= 4 else 2)
    axes[0].set_ylabel(ylabel)
    save(fig, figs, fname)


def fig_ratio(st, figs):
    """Ratio p_target / mean p(others); 1 means no discrimination."""
    fig_step_series(st, figs, "ratio", "03_ratio_target_vs_others.png",
                    "p(target) / mean p(others)", logy=True)


def fig_joint(ep, figs):
    """Exact probability of measuring the whole target sequence."""
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for i, n in enumerate(sorted(ep.n.unique())):
        s = ep[(ep.n == n) & (ep.model == "memory")]
        ax.plot(s.epoch, s.joint_prob, color=CAT[i], label="{}+{} (depth {})".format(n, n, int(s.depth.iloc[0])))
    ax.set_xlabel("epoch")
    ax.set_ylabel("P(exact sequence)  = Π p_t")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    save(fig, figs, "04_exact_sequence_probability.png")


def fig_hidden(ep, figs):
    """Hidden-state overlap and D-H entanglement, in separate panels."""
    fig, axes = panels(2)
    for i, n in enumerate(sorted(ep.n.unique())):
        s = ep[(ep.n == n) & (ep.model == "memory")]
        axes[0].plot(s.epoch, s.hidden_overlap_offdiag_max, color=CAT[i], label="{}+{}".format(n, n))
        axes[1].plot(s.epoch, s.ent_dh_bits_mean / n, color=CAT[i], label="{}+{}".format(n, n))
    axes[0].set_yscale("log")
    axes[0].set_title("Reg.H states: max |<h_i|h_j>|^2  (0 = orthogonal)", fontsize=9)
    axes[1].set_title("D–H entanglement before readout / n  (0 = product)", fontsize=9)
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
    save(fig, figs, "05_hidden_register.png")


def fig_grad(ep, figs):
    """Gradient norm per epoch, to check for barren plateaus."""
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for i, n in enumerate(sorted(ep.n.unique())):
        s = ep[(ep.n == n) & (ep.model == "memory")]
        ax.plot(s.epoch, s.grad_norm, color=CAT[i], label="{}+{}".format(n, n))
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("||grad||")
    ax.legend(fontsize=8)
    save(fig, figs, "06_gradient_norm.png")


def fig_dist(dist, figs):
    """Outcome probabilities per step at the last epoch (memory / control)."""
    for n in sorted(dist.n.unique()):
        d = dist[dist.n == n]
        e = d.epoch.max()
        models = [m for m in ("memory", "control") if m in set(d.model)]
        fig, axes = plt.subplots(1, len(models), figsize=(max(5, 0.16 * 2 ** n) * len(models), 2.6),
                                 squeeze=False)
        for ax, model in zip(axes[0], models):
            s = d[(d.model == model) & (d.epoch == e)]
            T = s.step.max() + 1
            M = s.pivot(index="step", columns="index", values="prob").to_numpy()
            im = ax.imshow(M, aspect="auto", cmap="Blues", vmin=0, vmax=1)
            tgt = s[s.is_target == 1][["step", "index"]].to_numpy()
            for t, i in tgt:
                ax.add_patch(plt.Rectangle((i - .5, t - .5), 1, 1, fill=False, ec=INK, lw=1.0))
            ax.set_yticks(range(T))
            ax.set_yticklabels(["t={}".format(t) for t in range(T)])
            ax.set_xlabel("Reg.D outcome index  (box = target)")
            ax.set_title("{}+{} {}  epoch {}".format(n, n, model, e), fontsize=9)
            ax.grid(False)
        fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, label="probability")
        fig.savefig(os.path.join(figs, "07_distribution_n{}.png".format(n)), dpi=160,
                    bbox_inches="tight")
        plt.close(fig)
        print("  ", os.path.join(figs, "07_distribution_n{}.png".format(n)))


def fig_summary(summ, figs):
    """Final values per n from summary.csv."""
    s = summ[summ.model == "memory"].sort_values("n")
    if not len(s):
        return
    fig, axes = panels(3)
    labels = ["{}+{}".format(n, n) for n in s.n]
    axes[0].plot(labels, s.final_p_target_min, "o-", color=CAT[0])
    axes[0].set_ylim(0, 1)
    axes[0].set_title("final min_t p(target)", fontsize=9)
    axes[1].plot(labels, s.final_ratio_geomean, "o-", color=CAT[0])
    axes[1].set_yscale("log")
    axes[1].set_title("final ratio (geo-mean over t)", fontsize=9)
    axes[2].plot(labels, s.depth, "o-", color=CAT[0], label="depth used")
    axes[2].plot(labels, s.depth_threshold, "o--", color=INK2, label="exact-solution threshold")
    axes[2].set_yscale("log")
    axes[2].set_title("depth", fontsize=9)
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("qubits")
    save(fig, figs, "08_summary_vs_n.png")


# --- 4. Main ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scaling_results")
    a = ap.parse_args()
    figs = os.path.join(a.out, "figures")
    rd = lambda name: pd.read_csv(os.path.join(a.out, name))
    ep = rd("all_epoch_metrics.csv")
    st = rd("all_step_metrics.csv")
    print("figures:", figs)
    fig_loss(ep, figs)
    fig_step_series(st, figs, "p_target", "02_p_target_per_step.png", "p(target)")
    fig_ratio(st, figs)
    fig_joint(ep, figs)
    fig_hidden(ep, figs)
    fig_grad(ep, figs)
    if os.path.exists(os.path.join(a.out, "all_distributions.csv")):
        fig_dist(rd("all_distributions.csv"), figs)
    if os.path.exists(os.path.join(a.out, "summary.csv")):
        fig_summary(rd("summary.csv"), figs)


if __name__ == "__main__":
    main()
