#!/usr/bin/env python3
"""HQRNN trained with SPSA on an IBM Quantum backend or the Aer simulator.

Usage: python hqrnn_hw_experiment.py --only 3 --hardware --backend ibm_pittsburgh
"""

# --- 1. Imports ---

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import subprocess
import sys
import time
import warnings
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

########################################################################
# CUDA_VISIBLE_DEVICES defaults to $HQRNN_CUDA_DEVICES, else GPU 2.
# JAX_PLATFORMS defaults to $HQRNN_JAX_PLATFORMS.
########################################################################
os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("HQRNN_CUDA_DEVICES", "2"))
os.environ.setdefault("JAX_PLATFORMS", os.environ.get("HQRNN_JAX_PLATFORMS", ""))

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import linalg, ndimage
from scipy.spatial.distance import cdist
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import ParameterVector
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "qiskit is required: pip install qiskit qiskit-ibm-runtime qiskit-aer"
    ) from exc


# --- 2. Configuration ---

@dataclass
class Cfg:
    # execution target
    hardware: bool = False
    backend: str = ""                      # explicit backend name, else preference list
    backend_prefs: tuple = ("ibm_pittsburgh", "ibm_kingston", "ibm_marrakesh",
                            "ibm_fez", "ibm_boston", "ibm_phoenix", "ibm_miami")
    fake: str = ""                         # e.g. "ibm_fez": offline calibration source
    calibrate_from: str = ""               # live backend name; calibration only, runs local
    noisy: bool = False                    # device-calibrated noise on the local Aer run
    emulate: bool = False                  # faithful device emulation
    schedule: str = "none"                 # none | alap | asap
    sim_dd: str = "XX"                     # off | XX | XY4, DD padded in locally
    sim_relax: bool = True                 # thermal relaxation during idle windows
    channel: str = ""                      # QiskitRuntimeService channel override
    instance: str = ""
    token: str = ""
    exec_mode: str = "batch"               # batch (billed per job) | job | session
    opt_level: int = 2
    fractional: str = "auto"               # auto | on | off
    zz_angle: str = "auto"                 # auto | free | folded
    dd: str = "runtime"                    # runtime | off
    dd_sequence: str = "XY4"
    twirling: bool = True
    max_retries: int = 3
    max_consecutive_fail: int = 5          # then save state and raise (resumable)
    qpu_budget_min: float = 0.0            # stop training before this; 0 = no cap
    qpu_job_s: float = 0.0                 # prior QPU s per job; 0 = measured value
    qpu_shot_s: float = 0.0                # prior QPU s per shot; 0 = rep delay + circuit
    rep_delay: float = 0.0                 # seconds between shots; 0 = device default
    fallback_backend: str = "ibm_fez"      # pipeline: used when the target is worse
    max_sim_qubits: int = 24               # statevector width cap for --noisy
    sim_threads: int = 0                   # Aer parallelism; 0 = let Aer decide
    sim_noise: str = "exact"               # exact | pauli (Pauli-twirled channels)
    sim_device: str = "auto"               # auto | CPU | GPU (needs qiskit-aer-gpu)
    calib_snapshot: str = ""               # frozen calibration: a pickled Target

    # what to run
    only: int = 0                          # 0 = both, 1 = model1 only, 3 = model3 only
    ablation: bool = False                 # run the full sweep
    arms: str = ""                         # comma-separated arm-name prefixes
    pipeline: bool = False                 # emulated sweep, then the winner on the QPU
    stage1_epochs: int = 2000
    hw_epochs: int = 5000
    stage1_parallel: int = 0               # arms emulated at once; 0 = auto
    stage1_spsa_avg: int = 0               # 0 = same as --spsa-avg
    target_family: str = "Nighthawk"       # processor family the pipeline targets
    target_revision: str = "2"
    select_by: str = "rank"                # rank | NN_Cond_Acc | raw_BFD | loss
    hw_max_restarts: int = 30

    # ansatz
    topology: str = "hw_line"              # hw_line | hw_cycle | hw_star | hw_ladder | cross_only | ring
    line_pattern: str = "alternating"      # alternating (D H D H ...) | blocked
    entangler: str = "zz"                  # zz (IsingZZ) | xx (IsingXX)
    final_u3: str = "auto"                 # data (Reg.D only) | all | none | auto
    label_gate: str = "auto"               # ry | rz | auto
    depth1: int = 1
    depth3: int = 1

    # SPSA schedule
    epochs: int = 0                        # 0 = auto, see resolve_epochs
    eval_every: int = 10
    seed: int = 42
    spsa_avg: int = 0                      # SPSA directions K per job; 0 = auto
    split_label_grad: bool = True          # drive lab[c] with L_c instead of the total

    # model 1
    m1_batch: int = 16
    m1_c: float = 0.05
    m1_lr: float = 0.01
    m1_shots: int = 128
    m1_pred_shots: int = 10                # samples per date
    m1_aggregate: str = "mean"             # mean | sign_vote | up_ratio (all are recorded)
    m1_record_all_rows: bool = False

    # model 3
    m3_c: float = 0.1
    m3_lr: float = 0.03
    m3_shots: int = 256                    # shots per label and parameter set
    m3_n_real: int = 64
    m3_csv: str = ""                       # digit CSV; "" = the repo config's path/URL
    m3_gen_shots: int = 2000               # per snapshot, per digit
    m3_final_gen: int = 5000               # final generation, per digit
    m3_select: int = 0                     # 0 = 40% of generated samples
    m3_cnn: bool = True
    m3_cnn_epochs: int = 60
    best_window: int = 10                  # moving-average window for best_params

    # MMD
    mmd_sigma1: float = 3.0
    mmd_sigma3: float = 3.0
    mmd_lambda: float = 0.5
    mmd_k: float = 15.0

    # optimiser
    clip_norm: float = 0.0                 # repo uses 1e-4; 0 disables
    weight_decay: float = 0.0              # repo uses 1e-3; 0 disables

    # FFF scheduler
    fff: bool | None = None                # find / fight / flee + cosine restarts; None = auto
    fff_restart_period: int = 100
    fff_restart_mult: float = 2.0
    fff_restart_decay: float = 0.9
    fff_warmup_ratio: float = 0.1
    fff_lr_min_ratio: float = 1e-3         # lr floor = lr_init * this
    fff_find_fight_rate: float = 2.0       # fight LR = find LR / this
    fff_fight_decay: float = 0.005
    fff_super_boost: float = 0.5
    fff_super_thresh: float = 0.2
    fff_super_window: int = 50
    fff_super_max: int = 0                 # 0 = no cap; > 0 caps the Super-Fight length
    fff_patience: int = 0                  # 0 = 500/20000 of --epochs, at least 50
    fff_cooldown: int = 10
    fff_protect: float = 0.20              # protection proportion pi
    fff_ema_beta: float = 0.95
    fff_stop_after: int = 10
    fff_best_entry: bool = True            # enter fight on a new all-time best
    fff_drop_start: float = 0.25
    fff_drop_end: float = 0.20
    fff_vol_window: int = 50
    fff_vol_start: float = 0.25
    fff_vol_end: float = 0.15
    fff_vol_patience: int = 10

    ########################################################################
    # Trigger thresholds at kappa = 1 (best 1.0, drop 2.0, vol 0.5) are not
    # in the paper. fff_adapt = False uses the repo's fixed thresholds.
    ########################################################################
    fff_adapt: bool = True                 # False = the repo's fixed relative thresholds
    fff_noise_window: int = 100            # epochs in the sigma estimate
    fff_drop_z: float = 2.0                # sharp-drop threshold at kappa = 1, in sigmas
    fff_vol_kappa: float = 0.5             # volatility threshold at kappa = 1: std / sigma - 1
    fff_best_z: float = 1.0                # new-best threshold at kappa = 1, in sigmas
    fff_adapt_every: int = 100             # unused
    fff_target_fights: float = 5.0         # entries per 1000 Find epochs
    fff_rm_eta: float = 0.7                # Robbins-Monro step a on log kappa
    fff_watchdog: float = 4.0              # force entry after this many 1/p_entry Find epochs
    fff_gain_min: float = 0.0              # optional bounds on kappa; 0 = unbounded
    fff_gain_max: float = 0.0
    fff_improve_window: int = 5            # Fight improvement window, epochs
    fff_improve_margin: float = 0.25       # required drop, in sigma / sqrt(window)

    # io
    out: str = "runs/hw_experiment"
    resume: bool = False
    rescore: bool = False                  # rebuild metrics from saved samples
    load_params: str = ""                  # trained_params.pkl, or a run directory
    use_best: bool = False                 # take best_params instead of the final
    eval_only: bool = False                # no training: generate and score only
    yes: bool = False
    mp4: bool = True
    fps: int = 6
    explicit: tuple = ()                   # Cfg fields the user set on the CLI


########################################################################
# "auto": model 3 uses the paper (label ry, final U3 on Reg.D, K 8, FFF on);
# model 1 keeps the legacy setup (label rz, no final U3, K 1, FFF off).
########################################################################
AUTO_MODEL3 = {"label_gate": "ry", "final_u3": "data", "spsa_avg": 8, "fff": True}
AUTO_MODEL1 = {"label_gate": "rz", "final_u3": "none", "spsa_avg": 1, "fff": False}
EPOCHS_MODEL3, EPOCHS_LEGACY = 2000, 1000


def resolve_epochs(cfg: "Cfg") -> "Cfg":
    """--epochs 0: 2000 when model 3 runs, 1000 for a model-1-only run."""
    if cfg.epochs > 0:
        return cfg
    return replace(cfg, epochs=EPOCHS_MODEL3 if cfg.only in (0, 3) else EPOCHS_LEGACY)


def resolve_cfg(cfg: "Cfg", model: int) -> "Cfg":
    """cfg with every "auto" option replaced by its value for `model` (1 or 3)."""
    table = AUTO_MODEL3 if model == 3 else AUTO_MODEL1
    upd = {}
    if cfg.label_gate == "auto":
        upd["label_gate"] = table["label_gate"]
    if cfg.final_u3 == "auto":
        upd["final_u3"] = table["final_u3"]
    if cfg.spsa_avg <= 0:
        upd["spsa_avg"] = table["spsa_avg"]
    if cfg.fff is None:
        upd["fff"] = table["fff"]
    return resolve_epochs(replace(cfg, **upd) if upd else cfg)


# paper hardware run; model 3 logs every difference at start-up
PAPER_HW = {
    "topology": "hw_line", "line_pattern": "alternating", "entangler": "zz",
    "depth3": 1, "final_u3": "data", "label_gate": "ry",
    "spsa_avg": 8, "m3_c": 0.1, "m3_shots": 256, "m3_lr": 0.03,
    "split_label_grad": True, "epochs": 2000, "clip_norm": 0.0, "weight_decay": 0.0,
    "mmd_sigma3": 3.0, "mmd_lambda": 0.5, "mmd_k": 15.0,
    "fff": True, "fff_adapt": True, "fff_noise_window": 100,
    "fff_rm_eta": 0.7, "fff_target_fights": 5.0, "fff_watchdog": 4.0,
    "fff_gain_min": 0.0, "fff_gain_max": 0.0,
    "fff_improve_window": 5, "fff_improve_margin": 0.25, "fff_protect": 0.2,
    "fff_restart_period": 100, "fff_restart_mult": 2.0, "fff_restart_decay": 0.9,
    "fff_warmup_ratio": 0.1, "fff_find_fight_rate": 2.0, "fff_fight_decay": 0.005,
    "fff_super_boost": 0.5, "fff_super_thresh": 0.2, "fff_super_window": 50,
    "fff_super_max": 0, "fff_cooldown": 10, "fff_ema_beta": 0.95,
    "fff_stop_after": 10, "fff_vol_window": 50, "fff_vol_patience": 10,
    "fff_best_entry": True,
}
PAPER_PATIENCE, PAPER_LR_MIN, PAPER_BACKEND = 50, 3e-5, "ibm_pittsburgh"


def paper_hw_differences(cfg: "Cfg", backend_name: str = "") -> list:
    """Options of a resolved model-3 cfg that differ from PAPER_HW; [] means none."""
    diff = []
    for k, want in PAPER_HW.items():
        got = getattr(cfg, k)
        same = (abs(float(got) - float(want)) <= 1e-12 * max(1.0, abs(float(want)))
                if isinstance(want, float) and not isinstance(want, bool)
                else got == want)
        if not same:
            diff.append(f"{k}={got!r} (paper: {want!r})")
    patience = (cfg.fff_patience if cfg.fff_patience > 0
                else max(50, int(round(cfg.epochs * 500 / 20000))))
    if patience != PAPER_PATIENCE:
        diff.append(f"FFF patience={patience} (paper: {PAPER_PATIENCE})")
    lr_min = cfg.m3_lr * cfg.fff_lr_min_ratio
    if abs(lr_min - PAPER_LR_MIN) > 1e-12:
        diff.append(f"eta_min={lr_min:g} (paper: {PAPER_LR_MIN:g})")
    if cfg.hardware and backend_name and backend_name != PAPER_BACKEND:
        diff.append(f"backend={backend_name} (paper: {PAPER_BACKEND})")
    return diff


########################################################################
# --pipeline is not the paper's run: depth 2 and the final U3 on all qubits.
########################################################################
PIPELINE_DEFAULTS = {
    "depth3": 2, "label_gate": "ry", "final_u3": "all", "spsa_avg": 8, "m3_lr": 0.03,
    "eval_every": 10, "twirling": False, "qpu_budget_min": 630.0,
}
# always applied by --pipeline
PIPELINE_FORCED = {"only": 3, "fff": True}


def parse_args() -> Cfg:
    d = Cfg()
    p = argparse.ArgumentParser(
        description="HQRNN trained with SPSA on IBM Quantum hardware or a local "
                    "simulator. The paper's hardware run (model 3 on ibm_pittsburgh) "
                    "is: --only 3 --hardware --backend ibm_pittsburgh",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--hardware", action="store_true", help="run on a real IBM QPU")
    p.add_argument("--backend", default=d.backend, help="explicit backend name")
    p.add_argument("--fake", default=d.fake,
                   help="offline fake backend (e.g. ibm_pittsburgh, ibm_fez) for "
                        "layout and calibration")
    p.add_argument("--calibrate-from", default=d.calibrate_from,
                   help="live backend to pull calibration from; execution stays local")
    p.add_argument("--noisy", action="store_true",
                   help="simulate with a noise model built from that device's calibration")
    p.add_argument("--emulate", action="store_true",
                   help="faithful device emulation: implies --noisy, schedules the "
                        "circuit so idle windows become explicit delays, pads them "
                        "with DD exactly as the Runtime does server-side, and applies "
                        "thermal relaxation during those delays. Without it a local "
                        "run sees ZERO idle decoherence, which for model 3 (7 rounds "
                        "of mid-circuit measurement) is the dominant error on real "
                        "hardware.")
    p.add_argument("--schedule", choices=["none", "alap", "asap"], default=d.schedule,
                   help="ALAP/ASAP scheduling; --emulate turns on alap by itself")
    p.add_argument("--sim-dd", choices=["off", "XX", "XY4"], default=d.sim_dd,
                   help="DD sequence padded into idle windows locally. Heron targets "
                        "expose no native Y, so XY4 falls back to XX there.")
    p.add_argument("--no-sim-relax", action="store_true",
                   help="skip the idle-window relaxation pass (gate and readout "
                        "errors only, i.e. what plain --noisy used to do)")
    p.add_argument("--channel", default=d.channel)
    p.add_argument("--instance", default=d.instance)
    p.add_argument("--mode", choices=["batch", "job", "session"], default=d.exec_mode,
                   help="batch/job bill only real execution time; session bills wall clock")
    p.add_argument("--opt-level", type=int, default=d.opt_level)
    p.add_argument("--fractional", choices=["auto", "on", "off"], default=d.fractional)
    p.add_argument("--zz-angle", choices=["auto", "free", "folded"], default=d.zz_angle,
                   help="folded keeps every RZZ angle in [0, pi/2] for native fractional RZZ")
    p.add_argument("--dd", choices=["runtime", "off"], default=d.dd)
    p.add_argument("--no-twirling", action="store_true")
    p.add_argument("--max-sim-qubits", type=int, default=d.max_sim_qubits,
                   help="width cap for --noisy; routing SWAPs can push ring past it")
    p.add_argument("--sim-threads", type=int, default=d.sim_threads,
                   help="Aer parallelism. One PUB holds every SPSA perturbation as "
                        "a separate circuit, so spreading those over cores is the "
                        "cheapest speedup a noisy run has. Set it to your core "
                        "count; 0 lets Aer decide.")
    p.add_argument("--sim-noise", choices=["exact", "pauli"], default=d.sim_noise,
                   help="exact keeps the Kraus form of thermal relaxation; pauli "
                        "twirls every gate and idle error into a Pauli channel with "
                        "the same process fidelity. Measured on the 14-qubit "
                        "depth-2 circuit (FakeMiami, 4 threads, gate fusion on): "
                        "20.4 vs 23.7 shots/s, so exact is the default everywhere")
    p.add_argument("--sim-device", choices=["auto", "CPU", "GPU"], default=d.sim_device,
                   help="auto uses the GPU when qiskit-aer-gpu is installed, with "
                        "batched shots: every trajectory of a mid-circuit-"
                        "measurement circuit runs in parallel on the device")
    p.add_argument("--calib-snapshot", default=d.calib_snapshot,
                   help="pickled Target to use as the calibration source (what "
                        "--pipeline writes, so every arm sees the same numbers)")
    p.add_argument("--only", type=int, choices=[0, 1, 3], default=d.only,
                   help="0 = model 1 and model 3 in one run, 1 = model 1 only, "
                        "3 = model 3 only (the paper's hardware experiment)")
    p.add_argument("--pipeline", action="store_true",
                   help="one command: emulate every topology arm on a frozen "
                        "calibration of the target device, pick the best by "
                        "best-checkpoint metrics, then train that topology on the "
                        "real device under --qpu-budget-min. Rerun the same "
                        "command to resume after any interruption.")
    p.add_argument("--stage1-epochs", type=int, default=d.stage1_epochs)
    p.add_argument("--hw-epochs", type=int, default=d.hw_epochs)
    p.add_argument("--stage1-parallel", type=int, default=d.stage1_parallel,
                   help="arms emulated at the same time (0 = all of them when "
                        "there are >= 8 cores or a GPU, else one)")
    p.add_argument("--stage1-spsa-avg", type=int, default=d.stage1_spsa_avg,
                   help="SPSA directions per epoch in stage 1 only (0 = --spsa-avg). "
                        "Emulation time is linear in it; the QPU stage is not "
                        "affected")
    p.add_argument("--target-family", default=d.target_family)
    p.add_argument("--target-revision", default=d.target_revision)
    p.add_argument("--select-by", choices=["rank", "NN_Cond_Acc", "raw_BFD", "loss"],
                   default=d.select_by,
                   help="rank = mean rank over the best-checkpoint conditioning "
                        "and sample-quality metrics")
    p.add_argument("--hw-max-restarts", type=int, default=d.hw_max_restarts)
    p.add_argument("--qpu-budget-min", type=float, default=d.qpu_budget_min,
                   help="hardware only: stop training while the final generation "
                        "still fits in this many QPU minutes (0 = no cap)")
    p.add_argument("--qpu-job-s", type=float, default=d.qpu_job_s,
                   help="prior of the per-job QPU overhead, refit from job_log. 0 = "
                        "what the ibm_fez runs measured: 1.77 s without twirling, "
                        "2.74 s with it")
    p.add_argument("--qpu-shot-s", type=float, default=d.qpu_shot_s,
                   help="prior of the per-shot QPU time, refit from job_log. 0 = the "
                        "device's rep delay + the scheduled circuit duration")
    p.add_argument("--rep-delay", type=float, default=d.rep_delay,
                   help="seconds between shots (SamplerV2 execution.rep_delay); 0 "
                        "keeps the device default. Nighthawk r1 has no reset and "
                        "defaults to 4 ms, which dominates QPU time; a shorter "
                        "delay leaves ~0.5*exp(-delay/T1) residual excitation, "
                        "which the emulator then models")
    p.add_argument("--fallback-backend", default=d.fallback_backend,
                   help="pipeline: run stage 3 here instead when the target is "
                        "worse for this experiment (lower success probability, "
                        "or the budget cannot hold --hw-epochs there but can here). "
                        "Empty disables the fallback.")
    p.add_argument("--max-consecutive-fail", type=int, default=d.max_consecutive_fail)
    p.add_argument("--best-window", type=int, default=d.best_window,
                   help="best_params = centre of the lowest moving-average loss "
                        "window, not the single noisiest-lucky epoch")
    p.add_argument("--ablation", action="store_true",
                   help="run every ablation arm back to back and compare them")
    p.add_argument("--arms", default=d.arms,
                   help="comma-separated arm-name prefixes to run, e.g. 00,01,02,03. "
                        "Empty runs all of them. The baseline 00 is always included "
                        "so the delta table has a reference.")
    p.add_argument("--topology",
                   choices=["hw_line", "hw_cycle", "hw_star", "cross_only",
                            "hw_ladder", "ring"],
                   default=d.topology,
                   help="hw_line is the zigzag chain of the paper's hardware ansatz: "
                        "D and H alternate along a path of the coupling map, one RZZ "
                        "on each of its n_q - 1 edges, no SWAPs. ring is the paper's "
                        "simulation ansatz")
    p.add_argument("--line-pattern", choices=["alternating", "blocked"], default=d.line_pattern)
    p.add_argument("--entangler", choices=["zz", "xx"], default=d.entangler,
                   help="two-qubit generator: IsingZZ (diagonal) or IsingXX")
    p.add_argument("--label-gate", choices=["auto", "ry", "rz"], default=d.label_gate,
                   help="class-label gate on Reg.H. ry is the paper's. rz is absorbed "
                        "by the U3 layer behind it (U3.RZ(a)=U3(t,p,m+a)) and is a "
                        "global phase on |0>, so row 0 can never carry the label. "
                        "auto = ry for model 3, rz for model 1 (its earlier default)")
    p.add_argument("--final-u3", choices=["auto", "data", "all", "none"],
                   default=d.final_u3,
                   help="U3 layer appended after the RZZ gates of every QRB. data = "
                        "on Reg.D only, the paper's hardware ansatz (3*n_D angles; "
                        "90 parameters for model 3 at depth 1). all = on every "
                        "qubit (3*n_q angles, 111 parameters; not the paper's "
                        "circuit). none = no final layer (69 parameters): a depth-1 "
                        "QRB then ends on a diagonal gate and Reg.H and the label "
                        "cancel out of the measurement distribution. auto = data "
                        "for model 3, none for model 1 (its earlier default)")
    p.add_argument("--final-1q", action="store_true",
                   help="old spelling of --final-u3 all (final U3 layer on ALL "
                        "qubits; not the paper's circuit)")
    p.add_argument("--mmd-lambda", type=float, default=d.mmd_lambda,
                   help="weight of the Gap-Matching class-separation term (0 disables it)")
    p.add_argument("--mmd-sigma3", type=float, default=d.mmd_sigma3)
    p.add_argument("--mmd-k", type=float, default=d.mmd_k)
    p.add_argument("--depth1", type=int, default=d.depth1)
    p.add_argument("--depth3", type=int, default=d.depth3,
                   help="ansatz depth of model 3 (paper hardware ansatz: 1)")
    p.add_argument("--epochs", type=int, default=d.epochs,
                   help="SPSA epochs. 0 = auto: 2000 whenever model 3 is in the run "
                        "(the paper's hardware run), 1000 with --only 1")
    p.add_argument("--eval-every", type=int, default=d.eval_every)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--no-split-label-grad", action="store_true",
                   help="drive every parameter from the smooth-max total. By default "
                        "lab[0] is driven by L0 and lab[1] by L1, which costs no extra "
                        "circuits because both terms are already measured.")
    p.add_argument("--spsa-avg", type=int, default=d.spsa_avg,
                   help="SPSA directions K averaged inside ONE job. The job round "
                        "trip is ~90%% of the wall clock, so raising this buys "
                        "gradient quality almost for free in wall time. 0 = auto: "
                        "8 for model 3 (paper: 4K = 32 parameter sets x 256 shots = "
                        "8192 shots per job), 1 for model 1")
    p.add_argument("--m1-batch", type=int, default=d.m1_batch)
    p.add_argument("--m1-shots", type=int, default=d.m1_shots)
    p.add_argument("--m1-c", type=float, default=d.m1_c)
    p.add_argument("--m1-lr", type=float, default=d.m1_lr)
    p.add_argument("--m1-pred-shots", type=int, default=d.m1_pred_shots)
    p.add_argument("--m1-aggregate", choices=["mean", "sign_vote", "up_ratio"],
                   default=d.m1_aggregate)
    p.add_argument("--m1-record-all-rows", action="store_true")
    p.add_argument("--m3-shots", type=int, default=d.m3_shots,
                   help="shots per class label and perturbed parameter set (paper: 256)")
    p.add_argument("--m3-c", type=float, default=d.m3_c,
                   help="SPSA perturbation size c (paper: 0.1)")
    p.add_argument("--m3-lr", type=float, default=d.m3_lr,
                   help="Adam learning rate eta_0, the peak of the FFF schedule "
                        "(paper: 0.03)")
    p.add_argument("--m3-csv", default=d.m3_csv,
                   help="digit CSV (label + 49 pixel columns) to read instead of the "
                        "path/URL in the repository's model-3 config; lets a run stay "
                        "offline")
    p.add_argument("--m3-gen-shots", type=int, default=d.m3_gen_shots)
    p.add_argument("--m3-final-gen", type=int, default=d.m3_final_gen)
    p.add_argument("--no-cnn", action="store_true")
    p.add_argument("--m3-cnn-epochs", type=int, default=d.m3_cnn_epochs)
    p.add_argument("--m3-select", type=int, default=d.m3_select,
                   help="samples kept per digit by the CNN filter (0 = 40%% of generated)")
    p.add_argument("--m3-n-real", type=int, default=d.m3_n_real)
    g = p.add_argument_group(
        "FFF scheduler",
        "The FFF-mode scheduler of App. D with the noise-adaptive Find->Fight "
        "entry and Fight improvement test of the paper's hardware experiment "
        "(App. C 2c), on by default for model 3. The LR peak is --m3-lr "
        "(eta_0 = 0.03) and the floor eta_min = 3e-5. The defaults are the "
        "paper's constants (Table IV digit column, App. C 2c).")
    g.add_argument("--fff", action="store_true",
                   help="find/fight/flee mode control + cosine warm restarts for "
                        "every model in the run. Without --fff or --no-fff it is on "
                        "for model 3 (the paper's noise-adaptive FFF-mode scheduler) "
                        "and off for model 1")
    g.add_argument("--no-fff", action="store_true",
                   help="constant learning rate for every model in the run")
    g.add_argument("--clip-norm", type=float, default=d.clip_norm,
                   help="global-norm gradient clip before Adam (repo: 1e-4, 0=off)")
    g.add_argument("--weight-decay", type=float, default=d.weight_decay,
                   help="decoupled weight decay (repo: 1e-3, 0=off)")
    g.add_argument("--fff-restart-period", type=int, default=d.fff_restart_period)
    g.add_argument("--fff-restart-mult", type=float, default=d.fff_restart_mult)
    g.add_argument("--fff-restart-decay", type=float, default=d.fff_restart_decay)
    g.add_argument("--fff-warmup-ratio", type=float, default=d.fff_warmup_ratio)
    g.add_argument("--fff-lr-min-ratio", type=float, default=d.fff_lr_min_ratio,
                   help="LR floor as a fraction of the peak (paper: eta_min = 3e-5 "
                        "at eta_0 = 0.03); the repo's 1e-8/0.1 lets the cosine reach "
                        "zero, which stalls SPSA")
    g.add_argument("--fff-find-fight-rate", type=float, default=d.fff_find_fight_rate)
    g.add_argument("--fff-fight-decay", type=float, default=d.fff_fight_decay)
    g.add_argument("--fff-super-boost", type=float, default=d.fff_super_boost)
    g.add_argument("--fff-patience", type=int, default=d.fff_patience,
                   help="FIGHT epochs without improvement before FLEE; 0 scales "
                        "the repo's 500-per-20000 to --epochs, with a minimum of 50 "
                        "(paper: 50 at 2000 epochs)")
    g.add_argument("--fff-cooldown", type=int, default=d.fff_cooldown)
    g.add_argument("--fff-protect", type=float, default=d.fff_protect,
                   help="protection proportion: no mode change during this fraction "
                        "of --epochs (paper: 0.2)")
    g.add_argument("--fff-ema-beta", type=float, default=d.fff_ema_beta)
    g.add_argument("--fff-stop-after", type=int, default=d.fff_stop_after)
    g.add_argument("--fff-no-best-entry", action="store_true",
                   help="do not enter fight just because a new all-time best "
                        "appeared; with a noisy loss this path fires constantly")
    g.add_argument("--fff-drop-start", type=float, default=d.fff_drop_start)
    g.add_argument("--fff-drop-end", type=float, default=d.fff_drop_end)
    g.add_argument("--fff-vol-window", type=int, default=d.fff_vol_window)
    g.add_argument("--fff-vol-start", type=float, default=d.fff_vol_start)
    g.add_argument("--fff-vol-end", type=float, default=d.fff_vol_end)
    g.add_argument("--fff-vol-patience", type=int, default=d.fff_vol_patience)
    g.add_argument("--fff-no-adapt", action="store_true",
                   help="NOT the paper's hardware run: use the fixed relative "
                        "thresholds of App. D (20-25%% one-epoch drop, 0.15-0.25 CV, "
                        "any new best) instead of the noise-adaptive rule of App. C 2c")
    g.add_argument("--fff-noise-window", type=int, default=d.fff_noise_window,
                   help="epochs over which the loss noise sigma = 1.4826/sqrt(2) * "
                        "median|l_t - l_(t-1)| is estimated (paper: 100)")
    g.add_argument("--fff-drop-z", type=float, default=d.fff_drop_z,
                   help="sharp-drop threshold at kappa = 1, in noise sigmas (the "
                        "paper does not state it; kappa adapts it)")
    g.add_argument("--fff-vol-kappa", type=float, default=d.fff_vol_kappa,
                   help="volatility threshold at kappa = 1: window std over noise "
                        "sigma, minus 1 (the paper does not state it)")
    g.add_argument("--fff-best-z", type=float, default=d.fff_best_z,
                   help="new-best threshold at kappa = 1, in sigmas of the 5-epoch "
                        "mean (the paper does not state it)")
    g.add_argument("--fff-improve-window", type=int, default=d.fff_improve_window,
                   help="Fight Mode counts an improvement when the mean of the last "
                        "this-many losses falls below its previous minimum ... (paper: 5)")
    g.add_argument("--fff-improve-margin", type=float, default=d.fff_improve_margin,
                   help="... by at least this many sigma/sqrt(window) (paper: 0.25)")
    g.add_argument("--fff-kappa-min", type=float, default=d.fff_gain_min,
                   help="optional lower bound on kappa; 0 = none (paper)")
    g.add_argument("--fff-kappa-max", type=float, default=d.fff_gain_max,
                   help="optional upper bound on kappa; 0 = none (paper)")
    g.add_argument("--fff-adapt-every", type=int, default=d.fff_adapt_every,
                   help="(no longer used; kept so old commands still parse)")
    g.add_argument("--fff-target-fights", type=float, default=d.fff_target_fights,
                   help="wanted fight entries per 1000 eligible FIND epochs. One "
                        "multiplier on all three bars follows a Robbins-Monro "
                        "update every FIND epoch, so the rate converges here "
                        "whatever the loss noise is")
    g.add_argument("--fff-rm-eta", type=float, default=d.fff_rm_eta,
                   help="Robbins-Monro step a in log kappa += a (1[entry] - p_entry) "
                        "(paper: 0.7; p_entry = --fff-target-fights / 1000 = 5e-3)")
    g.add_argument("--fff-watchdog", type=float, default=d.fff_watchdog,
                   help="force an entry after this many expected gaps of quiet "
                        "FIND epochs (4 -> 800 epochs at the default rate)")
    p.add_argument("--out", default=d.out)
    p.add_argument("--load-params", default=d.load_params,
                   help="trained_params.pkl (or a run directory containing one) to "
                        "start from instead of a random init")
    p.add_argument("--use-best", action="store_true",
                   help="load best_params rather than the final parameters")
    p.add_argument("--eval-only", action="store_true",
                   help="skip training entirely: generate with the loaded "
                        "parameters and score them. Combined with --emulate this "
                        "is the cheap way to ask what the device does to a model "
                        "trained elsewhere -- one generation instead of thousands "
                        "of training jobs.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--rescore", action="store_true",
                   help="recompute model 3 metrics from the .npy samples already "
                        "in --out and exit; no simulator, no QPU. Use this when "
                        "snapshots failed inside a metric but samples were saved.")
    p.add_argument("--yes", "-y", action="store_true", help="skip the cost confirmation")
    p.add_argument("--no-mp4", action="store_true")
    p.add_argument("--fps", type=int, default=d.fps)
    a = p.parse_args()
    explicit = set()
    for tok in sys.argv[1:]:
        act = p._option_string_actions.get(tok.split("=", 1)[0])
        if act is not None:
            explicit.add({"no_twirling": "twirling", "no_cnn": "m3_cnn",
                          "mode": "exec_mode", "final_1q": "final_u3",
                          "no_fff": "fff", "fff_no_adapt": "fff_adapt",
                          "fff_kappa_min": "fff_gain_min",
                          "fff_kappa_max": "fff_gain_max"}.get(act.dest, act.dest))
    if a.fff and a.no_fff:
        p.error("--fff and --no-fff exclude each other")
    if a.final_1q and a.final_u3 not in ("auto", "all"):
        p.error("--final-1q means --final-u3 all; it cannot be combined with "
                f"--final-u3 {a.final_u3}")
    final_u3 = "all" if a.final_1q else a.final_u3

    return resolve_epochs(Cfg(
        hardware=a.hardware, backend=a.backend, fake=a.fake,
        calibrate_from=a.calibrate_from, noisy=a.noisy or a.emulate,
        emulate=a.emulate,
        schedule=(a.schedule if a.schedule != "none"
                  else ("alap" if a.emulate else "none")),
        sim_dd=a.sim_dd, sim_relax=not a.no_sim_relax, channel=a.channel,
        instance=a.instance, exec_mode=a.mode, opt_level=a.opt_level,
        fractional=a.fractional, zz_angle=a.zz_angle, dd=a.dd,
        twirling=not a.no_twirling, max_sim_qubits=a.max_sim_qubits,
        sim_threads=max(0, a.sim_threads),
        only=a.only, ablation=a.ablation, arms=a.arms,
        topology=a.topology, entangler=a.entangler, final_u3=final_u3,
        label_gate=a.label_gate,
        mmd_lambda=a.mmd_lambda, mmd_sigma3=a.mmd_sigma3, mmd_k=a.mmd_k,
        line_pattern=a.line_pattern, depth1=a.depth1, depth3=a.depth3,
        epochs=max(0, a.epochs),
        eval_every=a.eval_every, seed=a.seed, spsa_avg=max(0, a.spsa_avg),
        split_label_grad=not a.no_split_label_grad,
        m1_batch=a.m1_batch, m1_c=a.m1_c,
        m1_lr=a.m1_lr, m1_shots=a.m1_shots, m1_pred_shots=a.m1_pred_shots,
        m1_aggregate=a.m1_aggregate, m1_record_all_rows=a.m1_record_all_rows,
        m3_c=a.m3_c, m3_lr=a.m3_lr, m3_shots=a.m3_shots, m3_gen_shots=a.m3_gen_shots,
        m3_final_gen=a.m3_final_gen, m3_cnn=not a.no_cnn,
        m3_cnn_epochs=a.m3_cnn_epochs, m3_select=a.m3_select, m3_n_real=a.m3_n_real,
        m3_csv=a.m3_csv,
        clip_norm=a.clip_norm, weight_decay=a.weight_decay,
        fff=True if a.fff else (False if a.no_fff else None),
        fff_restart_period=a.fff_restart_period,
        fff_restart_mult=a.fff_restart_mult, fff_restart_decay=a.fff_restart_decay,
        fff_warmup_ratio=a.fff_warmup_ratio, fff_lr_min_ratio=a.fff_lr_min_ratio,
        fff_find_fight_rate=a.fff_find_fight_rate, fff_fight_decay=a.fff_fight_decay,
        fff_super_boost=a.fff_super_boost, fff_patience=a.fff_patience,
        fff_cooldown=a.fff_cooldown, fff_protect=a.fff_protect,
        fff_ema_beta=a.fff_ema_beta, fff_stop_after=a.fff_stop_after,
        fff_best_entry=not a.fff_no_best_entry,
        fff_drop_start=a.fff_drop_start, fff_drop_end=a.fff_drop_end,
        fff_vol_window=a.fff_vol_window, fff_vol_start=a.fff_vol_start,
        fff_vol_end=a.fff_vol_end, fff_vol_patience=a.fff_vol_patience,
        fff_adapt=not a.fff_no_adapt, fff_noise_window=a.fff_noise_window,
        fff_drop_z=a.fff_drop_z, fff_vol_kappa=a.fff_vol_kappa,
        fff_best_z=a.fff_best_z, fff_adapt_every=a.fff_adapt_every,
        fff_target_fights=a.fff_target_fights, fff_rm_eta=a.fff_rm_eta,
        fff_watchdog=a.fff_watchdog,
        fff_improve_window=max(1, a.fff_improve_window),
        fff_improve_margin=a.fff_improve_margin,
        fff_gain_min=max(0.0, a.fff_kappa_min), fff_gain_max=max(0.0, a.fff_kappa_max),
        out=a.out, resume=a.resume, rescore=a.rescore,
        load_params=a.load_params, use_best=a.use_best, eval_only=a.eval_only,
        yes=a.yes, mp4=not a.no_mp4, fps=a.fps,
        sim_noise=a.sim_noise, sim_device=a.sim_device,
        calib_snapshot=a.calib_snapshot, pipeline=a.pipeline,
        stage1_epochs=a.stage1_epochs, hw_epochs=a.hw_epochs,
        stage1_parallel=a.stage1_parallel, stage1_spsa_avg=max(0, a.stage1_spsa_avg),
        target_family=a.target_family,
        target_revision=a.target_revision, select_by=a.select_by,
        hw_max_restarts=a.hw_max_restarts, qpu_budget_min=a.qpu_budget_min,
        qpu_job_s=max(0.0, a.qpu_job_s), qpu_shot_s=max(0.0, a.qpu_shot_s),
        rep_delay=max(0.0, a.rep_delay), fallback_backend=a.fallback_backend,
        max_consecutive_fail=max(1, a.max_consecutive_fail),
        best_window=max(1, a.best_window), explicit=tuple(sorted(explicit)),
    ))


def log(msg: str) -> None:
    tqdm.write(f"[{time.strftime('%H:%M:%S')}] {msg}")


# --- 3. Ansatz topology ---

@dataclass
class Topology:
    kind: str
    n_D: int
    n_H: int
    pos_D: list                 # chain position of each data qubit
    pos_H: list                 # chain position of each hidden qubit
    layers: list                # [[(pos_a, pos_b, edge_id), ...], ...]
    n_edges: int
    layout: list = None         # physical qubits, when the search already fixed them

    @property
    def n_total(self) -> int:
        return self.n_D + self.n_H

    def describe(self) -> str:
        roles = ["?"] * self.n_total
        for i, p in enumerate(self.pos_D):
            roles[p] = f"D{i}"
        for i, p in enumerate(self.pos_H):
            roles[p] = f"H{i}"
        return " ".join(roles)


def _greedy_edge_layers(edges: list) -> list:
    """Pack (a, b, id) edges into layers of pairwise disjoint edges."""
    layers: list = []
    for a, b, eid in edges:
        for layer in layers:
            if all(a not in (x, y) and b not in (x, y) for x, y, _ in layer):
                layer.append((a, b, eid))
                break
        else:
            layers.append([(a, b, eid)])
    return layers


def _bfs_tree(adj, s):
    dist, par, order = {s: 0}, {s: None}, [s]
    dq = deque([s])
    while dq:
        u = dq.popleft()
        for v in sorted(adj[u]):
            if v not in dist:
                dist[v] = dist[u] + 1
                par[v] = u
                order.append(v)
                dq.append(v)
    return dist, par, order


def find_shortest_cycle(adj, length: int, start_order):
    """One simple cycle of exactly `length` nodes, as an ordered node list."""
    for s in start_order:
        dist, par, order = _bfs_tree(adj, s)
        for u in order:
            for v in adj[u]:
                if par.get(u) == v or par.get(v) == u or v not in dist:
                    continue
                if dist[u] + dist[v] + 1 != length:
                    continue
                pu, x = [], u
                while x is not None:
                    pu.append(x); x = par[x]
                pv, x = [], v
                while x is not None:
                    pv.append(x); x = par[x]
                if len(set(pu) & set(pv)) != 1:      # must meet only at the root
                    continue
                cyc = pu[:-1] + list(reversed(pv))
                if len(set(cyc)) == length:
                    return cyc
    return None


def find_cycle_plus(adj, ecost, ncost, n_total: int, cyc_len: int = 12):
    """A `cyc_len` cycle plus enough pendant qubits to reach n_total."""
    extra = n_total - cyc_len
    if extra < 0:
        return None
    starts = sorted(adj, key=lambda q: (ncost(q), -len(adj[q])))
    best = None
    for s in starts[:60]:
        cyc = find_shortest_cycle(adj, cyc_len, [s])
        if cyc is None:
            continue
        inside = set(cyc)
        cands = sorted((ecost(u, v) + ncost(v), i, v)
                       for i, u in enumerate(cyc)
                       for v in adj[u] if v not in inside)
        picked, used = [], set()
        for _, i, v in cands:
            if v in used:
                continue
            picked.append((i, v)); used.add(v)
            if len(picked) == extra:
                break
        if len(picked) < extra:
            continue
        cost = (sum(ecost(cyc[i], cyc[(i + 1) % cyc_len]) for i in range(cyc_len))
                + sum(ecost(cyc[i], v) + ncost(v) for i, v in picked)
                + sum(ncost(q) for q in cyc))
        if best is None or cost < best[0]:
            best = (cost, cyc, picked)
    return best


def find_balanced_tree(adj, ecost, ncost, n_total: int, max_deg: int = 3,
                       diam_slack: int = 1):
    """Low-diameter n_total-node tree with exactly n_total/2 per colour."""
    half = n_total // 2
    found = []
    for s in sorted(adj, key=lambda q: (ncost(q), -len(adj[q]))):
        dist = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        order, par, depth = [s], {s: None}, {s: 0}
        inside = {s}
        count = [1, 0]
        deg = defaultdict(int)
        while len(order) < n_total:
            allowed = {c for c in (0, 1) if count[c] < half}
            cand = None
            for u in order:
                if deg[u] >= max_deg:
                    continue
                for v in adj[u]:
                    if v in inside or dist[v] % 2 not in allowed:
                        continue
                    key = (depth[u] + 1, ecost(u, v) + ncost(v), v, u)
                    if cand is None or key < cand:
                        cand = key
            if cand is None:
                break
            _, _, v, u = cand
            inside.add(v); order.append(v); par[v] = u; depth[v] = depth[u] + 1
            count[dist[v] % 2] += 1
            deg[u] += 1; deg[v] += 1
        if len(order) < n_total:
            continue
        tree = defaultdict(list)
        for v in order[1:]:
            tree[v].append(par[v]); tree[par[v]].append(v)
        diam = 0
        for u in order:
            d = {u: 0}; q2 = deque([u])
            while q2:
                x = q2.popleft()
                for y in tree[x]:
                    if y not in d:
                        d[y] = d[x] + 1; q2.append(y)
            diam = max(diam, max(d.values()))
        cost = sum(ecost(v, par[v]) for v in order[1:]) + sum(ncost(v) for v in order)
        found.append(((diam, cost), order, par, {v: dist[v] % 2 for v in order}))
    if not found:
        return None
    dmin = min(f[0][0] for f in found)
    return min((f for f in found if f[0][0] <= dmin + diam_slack),
               key=lambda f: (f[0][1], f[0][0]))


def make_topology(kind: str, n_D: int, n_H: int,
                  line_pattern: str = "alternating", backend=None) -> Topology:
    n_total = n_D + n_H

    if kind in ("hw_line", "cross_only"):
        pos_D, pos_H = [], []
        if line_pattern == "blocked":
            pos_D = list(range(n_D))
            pos_H = list(range(n_D, n_total))
        else:
            # interleave D and H as evenly as possible
            d = h = 0
            for p in range(n_total):
                take_d = (d * n_H <= h * n_D) if h < n_H else True
                if d >= n_D:
                    take_d = False
                if take_d:
                    pos_D.append(p)
                    d += 1
                else:
                    pos_H.append(p)
                    h += 1

        if kind == "hw_line":
            edges = [(p, p + 1, p) for p in range(n_total - 1)]
            layers = [
                [e for e in edges if e[0] % 2 == 0],
                [e for e in edges if e[0] % 2 == 1],
            ]
            layers = [ly for ly in layers if ly]
            n_edges = len(edges)
        else:  # cross_only
            edges = [(pos_D[i], pos_H[i], i) for i in range(min(n_D, n_H))]
            layers = _greedy_edge_layers(edges)
            n_edges = len(edges)
        return Topology(kind, n_D, n_H, pos_D, pos_H, layers, n_edges)

    if kind in ("hw_cycle", "hw_star"):
        if backend is None:
            raise ValueError(f"{kind} needs the backend: its shape is read off the "
                             f"coupling map, not assumed")
        adj = coupling_adjacency(backend)
        ec = lambda a, b: edge_cost(backend, a, b)
        nc = lambda q: node_cost(backend, q)
        if kind == "hw_cycle":
            # square lattice: boundary of a 2 x n/2 ladder, every edge D-H, 2 RZZ layers
            ladder, lcost = find_best_ladder(adj, ec, nc, n_total // 2)
            if ladder is not None and n_total % 2 == 0:
                rail_a, rail_b = ladder
                ring = list(rail_a) + list(reversed(rail_b))
                pos_D = [i for i in range(n_total) if i % 2 == 0]
                pos_H = [i for i in range(n_total) if i % 2 == 1]
                edges = [(k, (k + 1) % n_total, k) for k in range(n_total)]
                layers = [[e for e in edges if e[2] % 2 == 0],
                          [e for e in edges if e[2] % 2 == 1]]
                log(f"hw_cycle: {n_total}-cycle on the boundary of a 2x{n_total // 2} "
                    f"ladder {ring} (cost {lcost:.4f}; all {n_total} edges couple "
                    f"D to H, 2 RZZ layers)")
                return Topology(kind, n_D, n_H, pos_D, pos_H, layers, n_total,
                                layout=ring)
            # heavy-hex: a 12-cycle plus pendants
            found = find_cycle_plus(adj, ec, nc, n_total)
            if found is None:
                raise RuntimeError(
                    f"no {12}-cycle with {n_total - 12} free pendants in this "
                    f"coupling map; use --topology hw_line")
            cost, cyc, picked = found
            nodes = list(cyc) + [v for _, v in picked]
            pos = {q: i for i, q in enumerate(nodes)}
            pos_D, pos_H = [], []
            for i, q in enumerate(cyc):
                (pos_D if i % 2 == 0 else pos_H).append(pos[q])
            role = {}
            for (i, v) in picked:
                at_D = (i % 2 == 0)
                if at_D and len(pos_H) < n_H:        # opposite role keeps a D-H edge
                    pos_H.append(pos[v]); role[v] = "H"
                elif (not at_D) and len(pos_D) < n_D:
                    pos_D.append(pos[v]); role[v] = "D"
                elif len(pos_D) < n_D:
                    pos_D.append(pos[v]); role[v] = "D"
                else:
                    pos_H.append(pos[v]); role[v] = "H"
            intra = sum(1 for (i, v) in picked
                        if role[v] == ("D" if i % 2 == 0 else "H"))
            edges, eid = [], 0
            for i in range(len(cyc)):
                edges.append((pos[cyc[i]], pos[cyc[(i + 1) % len(cyc)]], eid)); eid += 1
            for (i, v) in picked:
                edges.append((pos[cyc[i]], pos[v], eid)); eid += 1
            log(f"hw_cycle: 12-cycle {cyc} + pendants {[v for _, v in picked]} "
                f"(cost {cost:.4f}; {len(edges) - intra}/{len(edges)} edges couple "
                f"D to H, {intra} stay inside one register)")
            return Topology(kind, n_D, n_H, sorted(pos_D), sorted(pos_H),
                            _greedy_edge_layers(edges), eid, layout=nodes)

        found = find_balanced_tree(adj, ec, nc, n_total)
        if found is None:
            raise RuntimeError(
                f"no {n_total}-node tree with a balanced bipartition in this "
                f"coupling map; use --topology hw_line")
        (diam, cost), nodes, par, side = found
        pos = {q: i for i, q in enumerate(nodes)}
        pos_D = sorted(pos[q] for q in nodes if side[q] == 0)
        pos_H = sorted(pos[q] for q in nodes if side[q] == 1)
        edges = [(pos[v], pos[par[v]], i) for i, v in enumerate(nodes[1:])]
        log(f"hw_star: {n_total}-node tree, diameter {diam} "
            f"(a path would be {n_total - 1}), cost {cost:.4f}, nodes {nodes}")
        return Topology(kind, n_D, n_H, pos_D, pos_H,
                        _greedy_edge_layers(edges), len(edges), layout=nodes)

    if kind == "hw_ladder":
        if n_D != n_H:
            raise ValueError("hw_ladder needs n_D == n_H")
        pos_D = list(range(n_D))
        pos_H = list(range(n_D, n_total))
        eid = 0
        rungs, rail_a, rail_b = [], [], []
        for i in range(n_D):
            rungs.append((pos_D[i], pos_H[i], eid)); eid += 1
        for i in range(n_D - 1):
            rail_a.append((pos_D[i], pos_D[i + 1], eid)); eid += 1
        for i in range(n_H - 1):
            rail_b.append((pos_H[i], pos_H[i + 1], eid)); eid += 1
        layers = [
            rungs,
            [e for e in rail_a if e[0] % 2 == 0] + [e for e in rail_b if (e[0] - n_D) % 2 == 0],
            [e for e in rail_a if e[0] % 2 == 1] + [e for e in rail_b if (e[0] - n_D) % 2 == 1],
        ]
        return Topology(kind, n_D, n_H, pos_D, pos_H, [ly for ly in layers if ly], eid)

    if kind == "ring":
        pos_D = list(range(n_D))
        pos_H = list(range(n_D, n_total))
        edges, eid = [], 0
        for i in range(n_D):
            edges.append((pos_D[i], pos_D[(i + 1) % n_D], eid)); eid += 1
        for i in range(n_H):
            edges.append((pos_H[i], pos_H[(i + 1) % n_H], eid)); eid += 1
        for i in range(min(n_D, n_H)):
            edges.append((pos_D[i], pos_H[i], eid)); eid += 1
        return Topology(kind, n_D, n_H, pos_D, pos_H, _greedy_edge_layers(edges), eid)

    raise ValueError(f"unknown topology '{kind}'")


# --- 4. Parameters ---

# params: t1q (depth, n_total, 3), zz (depth, n_edges), lab (n_classes, n_H), t1qf (n_final, 3)

FINAL_U3_MODES = ("data", "all", "none")


def final_layer_positions(topo: Topology, final_u3: str) -> list:
    """Chain positions under the final U3 layer: "data" (Reg.D), "all" or "none"."""
    if final_u3 == "data":
        return [topo.pos_D[i] for i in range(topo.n_D)]
    if final_u3 == "all":
        return list(range(topo.n_total))
    if final_u3 == "none":
        return []
    raise ValueError(f"final_u3 must be one of {FINAL_U3_MODES}, got '{final_u3}' "
                     f"(resolve 'auto' with resolve_cfg first)")


def init_params(depth: int, n_total: int, n_edges: int, n_H: int, n_classes: int,
                rng: np.random.Generator, n_final: int = 0) -> dict:
    """n_final = number of qubits under the final U3 layer (0 = no such layer)."""
    p = {
        "t1q": rng.standard_normal((depth, n_total, 3)) * np.sqrt(2.0 / (n_total * 3)),
        "zz": rng.standard_normal((depth, n_edges)) * np.sqrt(2.0 / depth),
        "lab": rng.standard_normal((n_classes, n_H)) * 0.1,
    }
    if n_final:
        p["t1qf"] = rng.standard_normal((n_final, 3)) * np.sqrt(2.0 / (n_total * 3))
    return p


def n_trainable(params: dict) -> int:
    return int(sum(np.asarray(v).size for v in params.values()))


def param_breakdown(params: dict) -> str:
    """'42 U3 + 13 RZZ + 21 final U3 + 14 label = 90' for the paper's circuit."""
    names = (("t1q", "U3"), ("zz", "RZZ"), ("t1qf", "final U3"), ("lab", "label"))
    parts = [f"{np.asarray(params[k]).size} {n}" for k, n in names if k in params]
    return " + ".join(parts) + f" = {n_trainable(params)}"


########################################################################
# Fractional backends only: RZZ angle = pi/4 (1 + sin w), not in the paper.
# --fractional off trains the angle directly on a CZ decomposition.
########################################################################
def zz_angle(w: np.ndarray, mode: str) -> np.ndarray:
    """Map SPSA parameters to RZZ angles: identity ("free") or pi/4 (1 + sin w) ("folded")."""
    if mode == "folded":
        return (np.pi / 4.0) * (1.0 + np.sin(w))
    return w


# --- 5. Parametric circuits ---

def build_circuit(topo: Topology, depth: int, seq_len: int, *,
                  use_reset: bool, use_encoding: bool, record_rows: list,
                  entangler: str = "zz", final_u3: str = "none",
                  label_gate: str = "ry"):
    """One unrolled HQRNN circuit with every angle left symbolic."""
    n_D, n_H, n_total = topo.n_D, topo.n_H, topo.n_total
    record_rows = sorted(record_rows)
    if label_gate not in ("ry", "rz"):
        raise ValueError(f"label_gate must be 'ry' or 'rz', got '{label_gate}' "
                         f"(resolve 'auto' with resolve_cfg first)")
    final_pos = final_layer_positions(topo, final_u3)

    pv = {
        "t1q": ParameterVector("t1q", depth * n_total * 3),
        "zz": ParameterVector("zz", depth * topo.n_edges),
        "lab": ParameterVector("lab", n_H),
        "enc": ParameterVector("enc", seq_len * n_D) if use_encoding else None,
        "t1qf": ParameterVector("t1qf", len(final_pos) * 3) if final_pos else None,
    }

    qr = QuantumRegister(n_total, "q")          # index == chain position
    cregs = {t: ClassicalRegister(n_D, f"row{t}") for t in record_rows}
    qc = QuantumCircuit(qr, *[cregs[t] for t in record_rows])

    for t in range(seq_len):
        if use_reset and t > 0:
            for i in range(n_D):
                qc.reset(qr[topo.pos_D[i]])
        lab_gate = qc.ry if label_gate == "ry" else qc.rz
        for i in range(n_H):
            lab_gate(pv["lab"][i], qr[topo.pos_H[i]])
        if use_encoding:
            for i in range(n_D):
                qc.ry(pv["enc"][t * n_D + i], qr[topo.pos_D[i]])
        for d in range(depth):
            for p in range(n_total):
                b = (d * n_total + p) * 3
                qc.u(pv["t1q"][b], pv["t1q"][b + 1], pv["t1q"][b + 2], qr[p])
            gate = qc.rxx if entangler == "xx" else qc.rzz
            for layer in topo.layers:
                for pa, pb, eid in layer:
                    gate(pv["zz"][d * topo.n_edges + eid], qr[pa], qr[pb])
        # final U3 layer; ending on the diagonal RZZ would hide Reg.H from the measurement
        for j, p_ in enumerate(final_pos):
            qc.u(pv["t1qf"][3 * j], pv["t1qf"][3 * j + 1],
                 pv["t1qf"][3 * j + 2], qr[p_])
        if t in cregs:
            for i in range(n_D):
                qc.measure(qr[topo.pos_D[i]], cregs[t][i])

    return qc, pv


class Binder:
    """Turns parameter dicts into the (N, n_params) array a SamplerV2 PUB takes."""

    def __init__(self, tqc: QuantumCircuit, pv: dict, zz_mode: str):
        order = list(tqc.parameters)
        col = {p: i for i, p in enumerate(order)}
        missing = [k for k, vec in pv.items()
                   if vec is not None and any(p not in col for p in vec)]
        if missing:
            raise RuntimeError(
                f"transpilation dropped parameters from {missing}; "
                f"retry with --opt-level 0"
            )
        self.n_params = len(order)
        self.idx = {k: np.array([col[p] for p in vec], dtype=np.int64)
                    for k, vec in pv.items() if vec is not None}
        self.zz_mode = zz_mode

    def values(self, params_list: list, labels: list, encodings=None) -> np.ndarray:
        """Row i of the PUB array from params_list[i], labels[i] and encodings[i]."""
        n = len(params_list)
        out = np.zeros((n, self.n_params), dtype=np.float64)
        for i, prm in enumerate(params_list):
            out[i, self.idx["t1q"]] = np.asarray(prm["t1q"], dtype=np.float64).ravel()
            out[i, self.idx["zz"]] = zz_angle(
                np.asarray(prm["zz"], dtype=np.float64), self.zz_mode).ravel()
            out[i, self.idx["lab"]] = np.asarray(prm["lab"], dtype=np.float64)[labels[i]]
            if "t1qf" in self.idx:
                out[i, self.idx["t1qf"]] = np.asarray(prm["t1qf"], dtype=np.float64).ravel()
            if encodings is not None and "enc" in self.idx:
                out[i, self.idx["enc"]] = np.pi * np.asarray(
                    encodings[i], dtype=np.float64).ravel()
        return out


# --- 6. Backend and physical layout ---

# batch mode by default: a Session bills wall-clock time, a Batch only job execution

EXEC_MODES = ("batch", "job", "session")


def get_service(cfg: Cfg):
    from qiskit_ibm_runtime import QiskitRuntimeService
    kwargs = {}
    if cfg.channel:
        kwargs["channel"] = cfg.channel
    if cfg.instance:
        kwargs["instance"] = cfg.instance
    if cfg.token:
        kwargs["token"] = cfg.token
    return QiskitRuntimeService(**kwargs)


def processor_type(backend) -> dict:
    """{'family': 'Nighthawk', 'revision': '2'} or {} when the backend hides it."""
    for get in (lambda b: b.processor_type,
                lambda b: b.configuration().processor_type):
        try:
            p = get(backend)
            if isinstance(p, dict) and p:
                return {k: str(v) for k, v in p.items()}
        except Exception:  # noqa: BLE001
            continue
    return {}


def rep_delay_info(backend):
    """(default rep delay, (min, max)) in seconds, or (None, None)."""
    try:
        info = backend.rep_delay_info
        if info and info[0]:
            return info
    except Exception:  # noqa: BLE001
        pass
    try:
        c = backend.configuration()
        d = getattr(c, "default_rep_delay", None)
        r = getattr(c, "rep_delay_range", None)
        if d:
            return float(d), (tuple(float(x) for x in r) if r else None)
    except Exception:  # noqa: BLE001
        pass
    return None, None


def chosen_rep_delay(cfg: Cfg, backend) -> float:
    """The rep delay a job on this backend will run with."""
    d, rng = rep_delay_info(backend)
    if cfg.rep_delay > 0:
        if rng and not (rng[0] - 1e-12 <= cfg.rep_delay <= rng[1] + 1e-12):
            return float(min(max(cfg.rep_delay, rng[0]), rng[1]))
        return float(cfg.rep_delay)
    return float(d) if d else 2.5e-4


def _frozen_backend_cls():
    from qiskit.providers import BackendV2, Options

    class FrozenBackend(BackendV2):
        """A calibration snapshot: a Target and a name, nothing that can execute."""

        def __init__(self, name, target, ptype=None, rep=None):
            super().__init__(name=name)
            self._target = target
            self.ptype = ptype or {}
            self.rep_delay_info = rep or (None, None)

        @property
        def target(self):
            return self._target

        @property
        def max_circuits(self):
            return None

        @property
        def processor_type(self):
            return self.ptype

        @classmethod
        def _default_options(cls):
            return Options()

        def run(self, *args, **kwargs):
            raise RuntimeError("calibration snapshot: execution stays local")

    return FrozenBackend


def freeze_calibration(backend, path: Path) -> None:
    blob = {"name": getattr(backend, "name", "backend"), "target": backend.target,
            "processor_type": processor_type(backend),
            "rep_delay": rep_delay_info(backend),
            "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(blob, f)


def load_calibration(path: str):
    with open(path, "rb") as f:
        blob = pickle.load(f)
    be = _frozen_backend_cls()(blob["name"], blob["target"], blob.get("processor_type"),
                               blob.get("rep_delay"))
    return be, blob


def open_backend(cfg: Cfg, min_qubits: int):
    """Return (backend, kind), kind in {"hardware", "calib", "aer"}; "calib" runs locally."""
    if cfg.hardware:
        service = get_service(cfg)
        names = [cfg.backend] if cfg.backend else list(cfg.backend_prefs)
        want_frac = cfg.fractional in ("auto", "on")
        for name in names:
            for frac in ([True, False] if want_frac else [False]):
                try:
                    be = service.backend(name, use_fractional_gates=frac)
                except TypeError:
                    be = service.backend(name)
                except Exception:
                    continue
                try:
                    if not be.status().operational:
                        continue
                except Exception:
                    pass
                log(f"backend: {be.name} (fractional_gates={frac})")
                return be, "hardware"
        cands = service.backends(simulator=False, operational=True,
                                 min_num_qubits=min_qubits)
        if not cands:
            raise RuntimeError("no operational backend with enough qubits")
        be = min(cands, key=lambda b: b.status().pending_jobs)
        log(f"backend (fallback): {be.name}")
        return be, "hardware"

    if cfg.calib_snapshot:
        be, blob = load_calibration(cfg.calib_snapshot)
        pt = blob.get("processor_type") or {}
        log(f"calibration source: snapshot of {be.name} "
            f"({pt.get('family', '?')} r{pt.get('revision', '?')}, taken "
            f"{blob.get('saved', '?')}; execution stays local)")
        return be, "calib"

    if cfg.calibrate_from:
        service = get_service(cfg)
        be = service.backend(cfg.calibrate_from,
                             use_fractional_gates=cfg.fractional in ("auto", "on"))
        log(f"calibration source: live {be.name} (execution stays local)")
        return be, "calib"

    if cfg.fake:
        from qiskit_ibm_runtime import fake_provider
        cls_name = "Fake" + "".join(
            w.capitalize() for w in cfg.fake.replace("ibm_", "").split("_"))
        cls = getattr(fake_provider, cls_name, None)
        if cls is None:
            raise RuntimeError(
                f"no fake backend {cls_name} in qiskit_ibm_runtime.fake_provider")
        log(f"calibration source: {cls_name} (execution stays local)")
        return cls(), "calib"

    return None, "aer"


def coupling_adjacency(backend) -> dict:
    adj = defaultdict(set)
    cm = backend.coupling_map
    edges = cm.get_edges() if cm is not None else []
    for a, b in edges:
        adj[int(a)].add(int(b))
        adj[int(b)].add(int(a))
    return dict(adj)


def _target_error(backend, names, key, default):
    try:
        tgt = backend.target
    except Exception:
        return default
    for name in names:
        try:
            if name not in tgt.operation_names:
                continue
            props = tgt[name]
        except Exception:
            continue
        for k in (key, tuple(reversed(key))):
            p = props.get(k)
            if p is not None and getattr(p, "error", None) is not None:
                return float(p.error)
    return default


def edge_cost(backend, a, b):
    return _target_error(backend, ("cz", "ecr", "cx", "rzz"), (a, b), 0.02)


def node_cost(backend, q):
    return _target_error(backend, ("measure",), (q,), 0.02)


def find_best_path(adj: dict, ecost, ncost, length: int, budget: int = 400000):
    """Cheapest simple path of `length` qubits in the coupling graph (DFS + pruning)."""
    best = [float("inf"), None]
    seen = [0]

    def dfs(path, visited, cost):
        if seen[0] > budget or cost >= best[0]:
            return
        seen[0] += 1
        if len(path) == length:
            best[0], best[1] = cost, list(path)
            return
        last = path[-1]
        nbrs = sorted(adj.get(last, ()), key=lambda n: ecost(last, n) + ncost(n))
        for n in nbrs:
            if n in visited:
                continue
            visited.add(n)
            path.append(n)
            dfs(path, visited, cost + ecost(last, n) + ncost(n))
            path.pop()
            visited.discard(n)

    starts = sorted(adj, key=lambda q: (ncost(q), -len(adj[q])))
    for s in starts:
        if seen[0] > budget:
            break
        dfs([s], {s}, ncost(s))
    if best[1] is None:
        raise RuntimeError(f"no path of {length} qubits found in the coupling map")
    return best[1], best[0]


def find_best_ladder(adj: dict, ecost, ncost, rungs: int, budget: int = 400000):
    """Cheapest 2 x `rungs` ladder subgraph, or None if the map has no 4-cycles."""
    best = [float("inf"), None]
    seen = [0]

    def extend(rail_a, rail_b, used, cost):
        if seen[0] > budget or cost >= best[0]:
            return
        seen[0] += 1
        if len(rail_a) == rungs:
            best[0], best[1] = cost, (list(rail_a), list(rail_b))
            return
        for na in sorted(adj.get(rail_a[-1], ()), key=lambda n: ecost(rail_a[-1], n)):
            if na in used:
                continue
            for nb in adj.get(rail_b[-1], ()):
                if nb in used or nb == na or nb not in adj.get(na, ()):
                    continue
                c = (cost + ecost(rail_a[-1], na) + ecost(rail_b[-1], nb)
                     + ecost(na, nb) + ncost(na) + ncost(nb))
                rail_a.append(na); rail_b.append(nb); used.update((na, nb))
                extend(rail_a, rail_b, used, c)
                rail_a.pop(); rail_b.pop(); used.discard(na); used.discard(nb)

    for a in sorted(adj, key=lambda q: ncost(q)):
        if seen[0] > budget:
            break
        for b in adj.get(a, ()):
            if b <= a:
                continue
            extend([a], [b], {a, b}, ecost(a, b) + ncost(a) + ncost(b))
    return best[1], best[0]


def describe_coupling(adj: dict) -> str:
    deg = defaultdict(int)
    for q, ns in adj.items():
        deg[len(ns)] += 1
    tri = sum(1 for a in adj for b in adj[a] for c in adj[a]
              if b < c and c in adj.get(b, ()))
    squares = 0
    for a in adj:
        for b in adj[a]:
            for c in adj[b]:
                if c == a:
                    continue
                squares += len((adj[c] & adj[a]) - {b})
    shape = "square-lattice-like" if squares else "heavy-hex-like (no 4-cycles)"
    degs = ", ".join(f"deg{k}={v}" for k, v in sorted(deg.items()))
    return f"{len(adj)} qubits, {degs}, 4-cycles={squares // 8}, triangles={tri // 3} -> {shape}"


def resolve_layout(backend, topo: Topology):
    """layout[chain position] = physical qubit, chosen to need zero SWAPs."""
    adj = coupling_adjacency(backend)
    ecost = lambda a, b: edge_cost(backend, a, b)
    ncost = lambda q: node_cost(backend, q)
    log(f"coupling map: {describe_coupling(adj)}")

    if topo.layout is not None:
        # hw_cycle / hw_star fixed their physical qubits during the search
        log(f"layout fixed by the {topo.kind} search: {topo.layout}")
        return list(topo.layout)

    if topo.kind == "hw_ladder":
        found, cost = find_best_ladder(adj, ecost, ncost, topo.n_D)
        if found is None:
            raise RuntimeError(
                "no 2xN ladder in this coupling map (heavy-hex has no 4-cycles); "
                "use --topology hw_line"
            )
        rail_a, rail_b = found
        layout = [0] * topo.n_total
        for i in range(topo.n_D):
            layout[topo.pos_D[i]] = rail_a[i]
            layout[topo.pos_H[i]] = rail_b[i]
        log(f"ladder layout cost={cost:.4f} railD={rail_a} railH={rail_b}")
        return layout

    path, cost = find_best_path(adj, ecost, ncost, topo.n_total)
    log(f"path layout cost={cost:.4f} physical={path}")
    return list(path)


# delays and barriers do not count as using a qubit
_PASSIVE_OPS = ("delay", "barrier")


def contract_to_used(tqc: QuantumCircuit):
    """Shrink a backend-width circuit to just the physical qubits it touches."""
    used = sorted({tqc.find_bit(q).index for inst in tqc.data
                   if inst.operation.name not in _PASSIVE_OPS
                   for q in inst.qubits})
    mapping = {p: i for i, p in enumerate(used)}
    qr = QuantumRegister(len(used), "q")
    small = QuantumCircuit(qr, *tqc.cregs)
    for inst in tqc.data:
        idx = [tqc.find_bit(q).index for q in inst.qubits]
        if not all(i in mapping for i in idx):
            continue                      # idle spectator outside the layout
        small.append(inst.operation, [qr[mapping[i]] for i in idx],
                     list(inst.clbits))
    small.global_phase = tqc.global_phase
    return small, used


def pauli_twirl_error(err):
    """The Pauli twirl of a QuantumError: diagonal of its chi matrix, renormalised."""
    from qiskit.quantum_info import Chi, pauli_basis
    from qiskit_aer.noise import pauli_error
    d = np.clip(np.diag(Chi(err).data).real, 0.0, None)
    d = d / d.sum()
    labels = pauli_basis(err.num_qubits).to_labels()
    return pauli_error([(lb, float(p)) for lb, p in zip(labels, d) if p > 1e-12])


def device_noise_model(backend, used: list, pauli: bool = False):
    """Aer noise model restricted to `used` physical qubits and renumbered."""
    from qiskit_aer.noise import NoiseModel
    from qiskit_aer.noise.device import (basic_device_gate_errors,
                                         basic_device_readout_errors)
    mapping = {p: i for i, p in enumerate(used)}
    nm = NoiseModel()
    n_gate = n_read = 0
    for name, qubits, error in basic_device_gate_errors(target=backend.target):
        if all(q in mapping for q in qubits):
            if pauli:
                error = pauli_twirl_error(error)
            nm.add_quantum_error(error, name, [mapping[q] for q in qubits],
                                 warnings=False)
            n_gate += 1
    for qubits, error in basic_device_readout_errors(target=backend.target):
        if qubits[0] in mapping:
            nm.add_readout_error(error, [mapping[qubits[0]]], warnings=False)
            n_read += 1
    log(f"noise model: {n_gate} gate errors{' (Pauli-twirled)' if pauli else ''}, "
        f"{n_read} readout errors on {len(used)} qubits")
    if n_gate == 0:
        log("WARNING: the target carried no gate errors; the run will be noiseless")
    return nm


# --- 7. Device emulation ---

# --emulate: ALAP schedule, local DD padding, thermal relaxation over idle delays


def idle_profile(qc: QuantumCircuit, dt: float):
    """(total idle seconds, per-qubit idle seconds) from explicit Delay ops."""
    idle = np.zeros(qc.num_qubits, dtype=np.float64)
    for inst in qc.data:
        if inst.operation.name != "delay":
            continue
        d = getattr(inst.operation, "duration", 0) or 0
        for q in inst.qubits:
            idle[qc.find_bit(q).index] += float(d)
    idle *= float(dt or 0.0)
    return float(idle.sum()), idle


def estimate_esp(tqc: QuantumCircuit, backend, rep_delay: float | None = None) -> dict:
    """Estimated success probability of one shot, split by where it is lost."""
    tgt = backend.target
    used = {tqc.find_bit(q).index for inst in tqc.data
            if inst.operation.name not in _PASSIVE_OPS for q in inst.qubits}
    circ = tqc
    if not any(i.operation.name == "delay" for i in tqc.data):
        try:
            from qiskit.transpiler import PassManager
            from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay
            circ = PassManager([ALAPScheduleAnalysis(target=tgt),
                                PadDelay(target=tgt)]).run(tqc)
        except Exception:  # noqa: BLE001
            circ = tqc
    lg = lr = li = 0.0
    n2q = 0
    for inst in circ.data:
        name = inst.operation.name
        qs = tuple(circ.find_bit(q).index for q in inst.qubits)
        if name == "delay":
            if qs[0] in used:
                qp = tgt.qubit_properties[qs[0]] if tgt.qubit_properties else None
                t2 = (qp.t2 if qp is not None and qp.t2 else None)
                if t2:
                    li -= float(inst.operation.duration or 0) * tgt.dt / t2
            continue
        try:
            props = tgt[name].get(qs) if name in tgt.operation_names else None
        except Exception:  # noqa: BLE001
            props = None
        err = getattr(props, "error", None) or 0.0
        if name == "measure":
            lr += np.log1p(-err)
        else:
            lg += np.log1p(-err)
            n2q += int(len(qs) == 2)
    try:
        dur = float(tqc.estimate_duration(tgt, unit="s"))
    except Exception:  # noqa: BLE001
        dur = float("nan")
    # no reset on the device: residual excitation from the previous shot
    lin = 0.0
    if rep_delay and "reset" not in tgt.operation_names:
        for q in used:
            try:
                t1 = float(tgt.qubit_properties[q].t1) or 1.0
            except Exception:  # noqa: BLE001
                continue
            lin += np.log1p(-0.5 * math.exp(-rep_delay / t1))
    return {"gates": float(np.exp(lg)), "readout": float(np.exp(lr)),
            "idle": float(np.exp(li)), "init": float(np.exp(lin)),
            "esp": float(np.exp(lg + lr + li + lin)),
            "two_qubit": n2q, "duration_s": dur}


def log_idle(qc: QuantumCircuit, backend, tag: str) -> float:
    try:
        dt = backend.target.dt
        t1 = [backend.target.qubit_properties[q].t1 for q in range(backend.num_qubits)]
        t1m = float(np.mean([v for v in t1 if v]))
    except Exception:
        return 0.0
    total, per_q = idle_profile(qc, dt)
    if total <= 0:
        return 0.0
    log(f"{tag}: idle {total * 1e6:.0f} us total, {per_q.mean() * 1e6:.0f} us mean / "
        f"{per_q.max() * 1e6:.0f} us worst per qubit; device T1 ~ {t1m * 1e6:.0f} us "
        f"-> worst qubit waits {per_q.max() / t1m:.1f} x T1")
    return total


def dd_sequence_for(name: str, target):
    """DD gate list, restricted to what the target can actually execute."""
    from qiskit.circuit.library import XGate, YGate
    if name.upper() == "XY4":
        try:
            if "y" in target.operation_names:
                return [XGate(), YGate(), XGate(), YGate()], "XY4"
        except Exception:
            pass
        log("target exposes no native Y; local DD falls back to XX (CPMG)")
    return [XGate(), XGate()], "XX"


def pad_dd(tqc: QuantumCircuit, backend, cfg: Cfg) -> QuantumCircuit:
    """Fill idle windows with a DD sequence, mirroring the Runtime's own padding."""
    if cfg.sim_dd == "off":
        return tqc
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDynamicalDecoupling
    seq, used_name = dd_sequence_for(cfg.sim_dd, backend.target)
    try:
        pm = PassManager([ALAPScheduleAnalysis(target=backend.target),
                          PadDynamicalDecoupling(target=backend.target,
                                                 dd_sequence=seq)])
        out = pm.run(tqc)
    except Exception as exc:  # noqa: BLE001
        log(f"local DD padding skipped ({exc.__class__.__name__}: {exc})")
        return tqc
    before = tqc.count_ops()
    after = out.count_ops()
    log(f"local DD {used_name}: +{after.get('x', 0) - before.get('x', 0)} X pulses "
        f"into idle windows, depth {tqc.depth()} to {out.depth()}")
    return out


_DELAY_UNIT_S = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "ps": 1e-12}


def add_idle_relaxation(qc: QuantumCircuit, backend, used: list,
                        pauli: bool = False) -> QuantumCircuit:
    """Thermal relaxation over the Delay instructions of a contracted circuit."""
    try:
        from qiskit_aer.noise.passes import RelaxationNoisePass
        from qiskit.circuit import Delay
    except Exception as exc:  # noqa: BLE001
        log(f"idle relaxation skipped ({exc})")
        return qc
    tgt = backend.target
    t1s, t2s = [], []
    for q in used:
        try:
            qp = tgt.qubit_properties[q]
            a = float(qp.t1) if qp.t1 else 1.0
            b = float(qp.t2) if qp.t2 else 1.0
        except Exception:
            a = b = 1.0
        # the relaxation channel is only physical for T2 <= 2*T1
        t1s.append(a)
        t2s.append(min(b, 2.0 * a))
    if pauli:
        from qiskit_aer.noise import thermal_relaxation_error
        out = qc.copy_empty_like()
        cache: dict = {}
        n_ch = 0
        for inst in qc.data:
            op = inst.operation
            if op.name != "delay":
                out.append(inst)
                continue
            q = qc.find_bit(inst.qubits[0]).index
            unit = getattr(op, "unit", "dt")
            dur = float(op.duration or 0) * (tgt.dt if unit == "dt"
                                             else _DELAY_UNIT_S.get(unit, 1.0))
            if dur <= 0:
                continue
            key = (q, round(dur * 1e12))
            if key not in cache:
                cache[key] = pauli_twirl_error(
                    thermal_relaxation_error(t1s[q], t2s[q], dur))
            out.append(cache[key], inst.qubits)
            n_ch += 1
        log(f"idle relaxation: {n_ch} Pauli-twirled relaxation channels replace "
            f"the delays (T1 {min(t1s) * 1e6:.0f}-{max(t1s) * 1e6:.0f} us, "
            f"T2 {min(t2s) * 1e6:.0f}-{max(t2s) * 1e6:.0f} us)")
        return out
    try:
        out = RelaxationNoisePass(t1s=t1s, t2s=t2s, dt=tgt.dt, op_types=[Delay])(qc)
    except Exception as exc:  # noqa: BLE001
        log(f"idle relaxation skipped ({exc.__class__.__name__}: {exc})")
        return qc
    n_ch = out.count_ops().get("quantum_channel", 0)
    log(f"idle relaxation: {n_ch} relaxation channels inserted over "
        f"{qc.count_ops().get('delay', 0)} delays "
        f"(T1 {min(t1s) * 1e6:.0f}-{max(t1s) * 1e6:.0f} us, "
        f"T2 {min(t2s) * 1e6:.0f}-{max(t2s) * 1e6:.0f} us)")
    return out


def add_init_error(qc: QuantumCircuit, backend, used: list, cfg: Cfg) -> QuantumCircuit:
    """Residual excitation left by the previous shot, on a device without reset."""
    tgt = backend.target
    if "reset" in tgt.operation_names:
        return qc                          # active reset between shots
    from qiskit_aer.noise import pauli_error
    rep = chosen_rep_delay(cfg, backend)
    ps = []
    for q in used:
        try:
            t1 = float(tgt.qubit_properties[q].t1) or 1.0
        except Exception:  # noqa: BLE001
            t1 = 1.0
        ps.append(0.5 * math.exp(-rep / t1))
    if max(ps) < 1e-3:
        log(f"passive init: rep delay {rep * 1e6:.0f} us, residual excitation "
            f"<= {max(ps):.1e} per qubit, not modelled")
        return qc
    out = qc.copy_empty_like()
    for i, p in enumerate(ps):
        out.append(pauli_error([("X", p), ("I", 1.0 - p)]), [qc.qubits[i]])
    for inst in qc.data:          # not compose(), which copies every channel
        out.append(inst)
    log(f"passive init: rep delay {rep * 1e6:.0f} us, residual excitation "
        f"{min(ps):.3f}-{max(ps):.3f} per qubit at the start of every shot")
    return out


def _params_survive(tqc: QuantumCircuit, pv: dict) -> bool:
    have = set(tqc.parameters)
    return all(all(p in have for p in vec) for vec in pv.values() if vec is not None)


def swap_free_check(tqc: QuantumCircuit, topo: Topology, layout: list):
    """(ok, n_off): ok when every two-qubit gate of `tqc` sits on an edge of `topo`."""
    allowed = {frozenset((layout[pa], layout[pb]))
               for layer in topo.layers for pa, pb, _ in layer}
    n_off = 0
    for inst in tqc.data:
        qs = inst.qubits
        if inst.operation.name == "swap":
            n_off += 1
            continue
        if len(qs) != 2 or inst.operation.name in ("barrier",):
            continue
        pair = frozenset(tqc.find_bit(q).index for q in qs)
        if pair not in allowed:
            n_off += 1
    return n_off == 0, n_off


def transpile_once(qc: QuantumCircuit, backend, cfg: Cfg, topo: Topology,
                   kind: str = "hardware", pv: dict | None = None):
    """Transpile once onto the chosen layout; returns (circuit, layout, noise_model, level)."""
    if backend is None:
        return qc, None, None, cfg.opt_level
    layout = resolve_layout(backend, topo)
    level = cfg.opt_level
    sched = None if cfg.schedule == "none" else cfg.schedule
    while True:
        pm = generate_preset_pass_manager(optimization_level=level,
                                          backend=backend, initial_layout=layout,
                                          scheduling_method=sched)
        try:
            tqc = pm.run(qc)
        except Exception as exc:  # noqa: BLE001
            if sched is None:
                raise
            # fractional RZZ duration depends on the still-free angle
            log(f"{sched} scheduling failed ({exc.__class__.__name__}: {exc}); "
                f"continuing unscheduled. If this backend has native fractional "
                f"RZZ, rerun with --fractional off to get idle-time emulation.")
            sched = None
            continue
        if pv is None or level == 0 or _params_survive(tqc, pv):
            break
        level -= 1
        log(f"optimisation level {level + 1} dropped trainable parameters; "
            f"retrying at level {level}")
    kind_tag = "model" if pv is None else "circuit"
    try:
        esp = estimate_esp(tqc, backend, chosen_rep_delay(cfg, backend))
        log(f"ESP on {getattr(backend, 'name', 'backend')}: gates {esp['gates']:.3f} "
            f"x readout {esp['readout']:.3f} x idle {esp['idle']:.3f} "
            + (f"x init {esp['init']:.3f} " if esp["init"] < 0.9995 else "")
            + f"= {esp['esp']:.4f} per shot")
        tqc.metadata = {**(tqc.metadata or {}), "esp": esp}
    except Exception as exc:  # noqa: BLE001
        log(f"ESP estimate skipped ({exc.__class__.__name__}: {exc})")
    ops = tqc.count_ops()
    two_q = sum(int(ops.get(g, 0)) for g in ("cz", "ecr", "cx", "rzz"))
    # SWAP-free: 1 native RZZ or 2 CZ/ECR per edge per layer per step
    logical_ops = qc.count_ops()
    n_ent = logical_ops.get("rzz", 0) + logical_ops.get("rxx", 0)
    per_ent = 1 if int(ops.get("rzz", 0)) else 2
    expected = n_ent * per_ent
    log(f"transpiled: depth={tqc.depth()} 2q_gates={two_q} "
        f"(SWAP-free would be {expected}) ops={dict(ops)}")
    if expected and two_q > expected * 1.05:
        log(f"WARNING: {two_q - expected} extra two-qubit gates; the router had to "
            f"add SWAPs, this topology does not embed in the coupling map")
    # exact SWAP check: every two-qubit gate must sit on a topology edge
    swap_free, n_off = swap_free_check(tqc, topo, layout)
    log(f"SWAP check: {'no SWAP: every two-qubit gate is on one of the ' if swap_free else 'FAILED: '}"
        f"{topo.n_edges} {topo.kind} couplers"
        + ("" if swap_free else f" ({n_off} two-qubit gates elsewhere)"))
    tqc.metadata = {**(tqc.metadata or {}), "swap_free": bool(swap_free)}
    if not swap_free and kind == "hardware" and topo.kind == "hw_line":
        raise RuntimeError(
            "the transpiled hw_line circuit contains two-qubit gates off the chosen "
            "path (SWAP routing); the paper's hardware circuit is SWAP-free")
    if kind == "hardware":
        return tqc, layout, None, level
    if not cfg.noisy:
        log("(calibration probe only: execution runs the logical circuit, noiseless)")
        return qc, layout, None, level
    if cfg.emulate and sched:
        tqc = pad_dd(tqc, backend, cfg)
    elif cfg.emulate:
        log("WARNING: --emulate could not schedule this circuit, so idle windows "
            "are invisible and no idle decoherence will be simulated")
    small, used = contract_to_used(tqc)
    log(f"noisy simulation on {len(used)} contracted qubits (physical {used})")
    if len(used) > cfg.max_sim_qubits:
        raise RuntimeError(
            f"{len(used)} qubits after routing exceeds --max-sim-qubits "
            f"({cfg.max_sim_qubits}); raise it, use --topology hw_line, or drop --noisy")
    if len(used) > 20:
        log(f"WARNING: {len(used)}-qubit statevector, this arm will be slow")
    if cfg.emulate and sched:
        log_idle(small, backend, "emulated circuit")
        if cfg.sim_relax:
            small = add_idle_relaxation(small, backend, used,
                                        pauli=cfg.sim_noise == "pauli")
    if cfg.emulate:
        small = add_init_error(small, backend, used, cfg)
    if (tqc.metadata or {}).get("esp"):
        small.metadata = {**(small.metadata or {}), "esp": tqc.metadata["esp"]}
    return (small, layout,
            device_noise_model(backend, used, pauli=cfg.sim_noise == "pauli"), level)


# --- 8. Execution ---

class Runner:
    """Submits PUBs and returns DataBins, tracking QPU usage per job."""

    def __init__(self, cfg: Cfg, backend, kind: str, exec_mode: str = "batch"):
        self.cfg = cfg
        self.backend = backend
        self.kind = kind
        self.exec_mode = exec_mode
        self._ctx = None
        self.jobs = 0
        self.shots = 0
        self.pubs = 0
        self.qpu_seconds = 0.0
        self.job_log: list = []
        # first accepted error-suppression level, reused by later jobs
        self.supp_level = 0
        # shots to estimated QPU seconds when the service reports no usage
        self.cost_model = None

    # context
    def __enter__(self):
        if self.kind == "hardware" and self.exec_mode in ("batch", "session"):
            self._open_ctx()
        return self

    def __exit__(self, *exc):
        self._close_ctx()
        return False

    def _open_ctx(self):
        from qiskit_ibm_runtime import Batch, Session
        cls = Batch if self.exec_mode == "batch" else Session
        self._ctx = cls(backend=self.backend)
        log(f"opened {self.exec_mode} {getattr(self._ctx, 'session_id', '')}")

    def _close_ctx(self):
        if self._ctx is not None:
            try:
                self._ctx.close()
            except Exception:
                pass
            self._ctx = None

    # sampler
    SUPP_LEVELS = ("full", "no_gate_twirl", "plain")

    def _sampler(self, shots_per_randomization=None, level: int = 0,
                 noise_model=None):
        if self.kind != "hardware":
            from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
            bo = {"fusion_enable": True, "fusion_threshold": 8}
            if noise_model is not None:
                bo["noise_model"] = noise_model
            if aer_device(self.cfg) == "GPU":
                bo["device"] = "GPU"
                bo["batched_shots_gpu"] = True
            elif self.cfg.sim_threads:
                bo["max_parallel_experiments"] = self.cfg.sim_threads
                bo["max_parallel_threads"] = self.cfg.sim_threads
            # vary the seed per job so repeated snapshots differ
            return AerSamplerV2(seed=self.cfg.seed + self.jobs,
                                options={"backend_options": bo} if bo else None)

        from qiskit_ibm_runtime import SamplerV2
        mode = self._ctx if self._ctx is not None else self.backend
        s = SamplerV2(mode=mode)
        if self.cfg.rep_delay > 0:
            s.options.execution.rep_delay = chosen_rep_delay(self.cfg, self.backend)
        if level >= 2:
            s.options.twirling.enable_gates = False
            s.options.twirling.enable_measure = False
            s.options.dynamical_decoupling.enable = False
            return s
        gates = self.cfg.twirling and level < 1
        s.options.twirling.enable_gates = gates
        s.options.twirling.enable_measure = self.cfg.twirling
        if self.cfg.twirling:
            s.options.twirling.num_randomizations = "auto"
            s.options.twirling.shots_per_randomization = (
                shots_per_randomization if shots_per_randomization else "auto")
        if self.cfg.dd == "runtime":
            s.options.dynamical_decoupling.enable = True
            s.options.dynamical_decoupling.sequence_type = self.cfg.dd_sequence
        return s

    # run
    def run(self, pubs: list, tag: str = "", shots_per_randomization=None,
            noise_model=None) -> list:
        """Run [(circuit, values[N, P] or None, shots)] and return one DataBin per PUB."""
        last_exc = None
        for attempt in range(self.cfg.max_retries):
            level = min(self.supp_level + attempt, len(self.SUPP_LEVELS) - 1)
            try:
                t0 = time.time()
                sampler = self._sampler(shots_per_randomization, level=level,
                                        noise_model=noise_model)
                job = sampler.run(pubs)
                result = job.result()
                wall = time.time() - t0
                usage = self._usage(job)
                self.jobs += 1
                self.pubs += len(pubs)
                n_shots = sum(int(p[2]) * (1 if p[1] is None else len(p[1])) for p in pubs)
                self.shots += n_shots
                est = False
                if usage != usage and self.kind == "hardware" and self.cost_model:
                    usage, est = float(self.cost_model(n_shots)), True
                if usage == usage:  # not NaN
                    self.qpu_seconds += usage
                if level > self.supp_level:
                    log(f"error suppression pinned to '{self.SUPP_LEVELS[level]}' "
                        f"for the rest of the run")
                    self.supp_level = level
                self.job_log.append({
                    "tag": tag, "job_id": getattr(job, "job_id", lambda: "")(),
                    "pubs": len(pubs), "shots": n_shots,
                    "suppression": self.SUPP_LEVELS[level],
                    "wall_s": round(wall, 2),
                    "qpu_s": None if usage != usage else round(usage, 3),
                    "qpu_estimated": est,
                })
                return [result[i].data for i in range(len(pubs))]
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                log(f"job failed ({tag}, attempt {attempt + 1}, "
                    f"{self.SUPP_LEVELS[level]}): {exc}")
                # recycle the context only for session errors
                text = str(exc).lower()
                if (self.exec_mode in ("batch", "session")
                        and any(w in text for w in ("session", "batch", "closed",
                                                    "expired", "timeout"))):
                    self._close_ctx()
                    self._open_ctx()
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"job '{tag}' failed after retries") from last_exc

    @staticmethod
    def _usage(job) -> float:
        """Seconds of QPU time actually billed for this job."""
        try:
            u = job.usage()
            if isinstance(u, (int, float)):
                return float(u)
        except Exception:
            pass
        try:
            m = job.metrics() or {}
            u = m.get("usage")
            if isinstance(u, dict):
                for k in ("quantum_seconds", "seconds", "executionSpans"):
                    if isinstance(u.get(k), (int, float)):
                        return float(u[k])
            if isinstance(m.get("usage_seconds"), (int, float)):
                return float(m["usage_seconds"])
        except Exception:
            pass
        return float("nan")

    def summary(self) -> dict:
        return {"jobs": self.jobs, "pubs": self.pubs, "shots": self.shots,
                "qpu_seconds": round(self.qpu_seconds, 2)}

    def state(self) -> dict:
        return {"jobs": self.jobs, "pubs": self.pubs, "shots": self.shots,
                "qpu_seconds": self.qpu_seconds, "job_log": list(self.job_log),
                "supp_level": self.supp_level}

    def load_state(self, st: dict) -> None:
        """Carry the QPU tally across --resume, so a budget spans restarts."""
        self.jobs = int(st.get("jobs", 0)); self.pubs = int(st.get("pubs", 0))
        self.shots = int(st.get("shots", 0))
        self.qpu_seconds = float(st.get("qpu_seconds", 0.0))
        self.job_log = list(st.get("job_log", []))
        self.supp_level = int(st.get("supp_level", self.supp_level))


_AER_DEVICE: str | None = None


def aer_device(cfg: Cfg) -> str:
    """CPU or GPU for local simulation, decided once per process."""
    global _AER_DEVICE
    if _AER_DEVICE is None:
        avail = ()
        try:
            from qiskit_aer import AerSimulator
            avail = tuple(AerSimulator().available_devices())
        except Exception:  # noqa: BLE001
            pass
        want = cfg.sim_device
        _AER_DEVICE = "GPU" if want in ("auto", "GPU") and "GPU" in avail else "CPU"
        if want == "GPU" and _AER_DEVICE != "GPU":
            log("WARNING: --sim-device GPU, but this qiskit-aer has no GPU support "
                "(pip install qiskit-aer-gpu); simulating on CPU")
        log(f"Aer device: {_AER_DEVICE}"
            + (" (batched shots)" if _AER_DEVICE == "GPU" else ""))
    return _AER_DEVICE


# --- 9. Result decoding ---

def decode_register(databin, name: str, n_bits: int) -> np.ndarray:
    """Decode a DataBin register to an int array (..., n_bits), out[..., i] = clbit i."""
    ba = getattr(databin, name)
    arr = np.asarray(ba.array, dtype=np.uint8)
    bits = np.unpackbits(arr, axis=-1, bitorder="big")   # clbit n-1 ... clbit 0
    bits = bits[..., -n_bits:][..., ::-1]                # clbit 0 ... clbit n-1
    return bits.astype(np.int8)


def selfcheck_decoder(databin, name: str, n_bits: int) -> None:
    """Cross-check the fast decoder against Qiskit's own bitstring rendering."""
    try:
        ba = getattr(databin, name)
        strings = ba.get_bitstrings()
        if not strings:
            return
        ref = np.array([[int(c) for c in reversed(s[-n_bits:])] for s in strings[:8]],
                       dtype=np.int8)
        got = decode_register(databin, name, n_bits).reshape(-1, n_bits)[:8]
        if not np.array_equal(ref, got):
            raise RuntimeError("bit-order self-check FAILED -- decode_register is wrong")
        log(f"bit-order self-check passed on register '{name}'")
    except AttributeError:
        pass


def bits_to_class(bits: np.ndarray, n_D: int) -> np.ndarray:
    return bits.astype(np.int64) @ (2 ** np.arange(n_D - 1, -1, -1, dtype=np.int64))


# --- 10. SPSA ---

class NumpyAdam:
    """Adam with a per-step learning rate, matching the repo's optax chain."""

    def __init__(self, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8,
                 clip_norm=0.0, weight_decay=0.0):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.clip_norm = float(clip_norm)
        self.weight_decay = float(weight_decay)
        self.t = 0
        self.m: dict = {}
        self.v: dict = {}

    def update(self, params: dict, grads: dict, lr: float | None = None) -> dict:
        self.t += 1
        step = float(self.lr if lr is None else lr)
        if not self.m:
            self.m = {k: np.zeros_like(np.asarray(v, dtype=np.float64))
                      for k, v in params.items()}
            self.v = {k: np.zeros_like(np.asarray(v, dtype=np.float64))
                      for k, v in params.items()}
        g_all = {k: np.asarray(grads[k], dtype=np.float64) for k in params}
        if self.clip_norm > 0.0:
            total = math.sqrt(sum(float((g * g).sum()) for g in g_all.values()))
            if total > self.clip_norm:
                scale = self.clip_norm / (total + 1e-12)
                g_all = {k: g * scale for k, g in g_all.items()}
        out = {}
        for k in params:
            g = g_all[k]
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * g ** 2
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            p = np.asarray(params[k], dtype=np.float64)
            direction = m_hat / (np.sqrt(v_hat) + self.eps)
            if self.weight_decay > 0.0:
                direction = direction + self.weight_decay * p
            out[k] = p - step * direction
        return out

    def state(self) -> dict:
        return {"t": self.t, "m": self.m, "v": self.v, "lr": self.lr}

    def load(self, st: dict) -> None:
        self.t, self.m, self.v = st["t"], st["m"], st["v"]


def sample_rademacher(params: dict, rng: np.random.Generator) -> dict:
    return {k: rng.choice(np.array([-1.0, 1.0]), size=np.asarray(v).shape)
            for k, v in params.items()}


def perturb(params: dict, delta: dict, sign: float, c: float) -> dict:
    return {k: np.asarray(params[k], dtype=np.float64) + sign * c * np.asarray(delta[k])
            for k in params}



# --- 11. FFF scheduler ---

class NoiseTracker:
    """Noise floor sigma = 1.4826 median|diff| / sqrt(2) of a loss series."""

    def __init__(self, window: int):
        self.window = int(max(8, window))
        self.diffs = deque(maxlen=self.window)
        self.vals = deque(maxlen=self.window)
        self._prev = None

    def add(self, loss: float) -> None:
        if not np.isfinite(loss):
            return
        if self._prev is not None:
            self.diffs.append(abs(loss - self._prev))
        self._prev = float(loss)
        self.vals.append(float(loss))

    def ready(self) -> bool:
        return len(self.diffs) >= max(8, self.window // 4)

    def sigma(self) -> float:
        if not self.ready():
            return float("nan")
        return float(1.4826 * np.median(self.diffs) / np.sqrt(2.0))

    def cv(self) -> float:
        sd = self.sigma()
        if sd != sd or not self.vals:
            return float("nan")
        return float(sd / (abs(np.mean(self.vals)) + 1e-12))

    def state(self) -> dict:
        return {"diffs": list(self.diffs), "vals": list(self.vals), "prev": self._prev}

    def load(self, st: dict) -> None:
        self.diffs = deque(st["diffs"], maxlen=self.window)
        self.vals = deque(st["vals"], maxlen=self.window)
        self._prev = st["prev"]


@dataclass
class FffState:
    mode: str = "find"                 # find | fight | flee
    best_loss: float = float("inf")
    ema_loss: float = float("inf")
    no_improve: int = 0
    cooldown: int = 0
    flee_left: int = 0
    fight_count: int = 0
    flee_count: int = 0
    finished: bool = False
    fight_entry_lr: float = 0.0
    vol_strikes: int = 0
    is_super: bool = False
    super_len: int = 0
    fight_start: int = -1
    find_len: int = 0                  # eligible FIND epochs since the last entry
    best_fast: float = float("inf")    # lowest 5-epoch mean seen


class CosineRestarts:
    """Warm-restart cosine schedule with the fight and warm-start overrides."""

    def __init__(self, cfg: "Cfg", lr_init: float, max_epochs: int):
        self.cfg = cfg
        self.lr_init = float(lr_init)
        self.lr_min = float(lr_init) * float(cfg.fff_lr_min_ratio)
        self.max_epochs = int(max(1, max_epochs))
        self.cycles = self._build()
        self.idx = 0
        self.anchor = 0
        self.warm_active = False
        self.warm_start = -1
        self.warm_steps = 0
        self.warm_peak = None
        self.warm_decay = False
        self.fight_active = False
        self.fight_start = -1
        self.fight_entry_lr = 0.0

    def _build(self) -> list:
        cycles, made = [], 0
        period = max(1, int(self.cfg.fff_restart_period))
        peak = self.lr_init
        while made < self.max_epochs:
            steps = min(period, self.max_epochs - made)
            cycles.append({"steps": int(steps), "peak": float(peak),
                           "is_final": made + steps >= self.max_epochs})
            made += steps
            if not cycles[-1]["is_final"]:
                period = max(1, int(period * self.cfg.fff_restart_mult))
                peak *= self.cfg.fff_restart_decay
        return cycles

    def _cosine(self, t: int, cyc: dict) -> float:
        total = max(1, cyc["steps"])
        if t >= total:
            return self.lr_min
        cos = 0.5 * (1.0 + math.cos(math.pi * t / total))
        return max(self.lr_min, self.lr_min + (cyc["peak"] - self.lr_min) * cos)

    def _warmup(self, t: int, T: int, peak: float) -> float:
        if T <= 0:
            return peak
        s = min(max(t, 0), T)
        return self.lr_min + (peak - self.lr_min) * (s / T)

    def lr(self, step: int, st: FffState) -> float:
        cur = self.cycles[self.idx]
        if self.warm_decay and (step - self.anchor) >= cur["steps"]:
            self.warm_decay = False

        fighting = st.mode == "fight"
        if self.fight_active and not fighting:          # fight just ended
            self.fight_active = False
            length = max(1, step - (self.fight_start if self.fight_start >= 0 else step))
            if self.cfg.fff_warmup_ratio > 0:
                self.warm_active = True
                self.warm_start = step
                # warm-up as long as the Flee Mode
                self.warm_steps = max(1, int(math.ceil(length * self.cfg.fff_warmup_ratio)))
            new_peak = max(self.lr_min,
                           cur["peak"] * self.cfg.fff_restart_decay
                           * max(0.0, 1.0 - length / self.max_epochs))
            if self.idx < len(self.cycles) - 1:
                self.idx += 1
            cur = self.cycles[self.idx]
            cur["peak"] = float(new_peak)
            self.anchor = step
            self.warm_peak = float(new_peak)
            self.warm_decay = False

        if fighting:
            if not self.fight_active:
                self.fight_active = True
                self.fight_start = step
                base = (cur["peak"] if self.warm_active
                        else self._cosine(step - self.anchor, cur))
                self.fight_entry_lr = max(float(base), float(st.fight_entry_lr or 0.0))
            # eta_t = eta_min + (eta_find / r_ff - eta_min) exp(-lambda_fd s)
            prog = step - self.fight_start
            start = max(self.fight_entry_lr / max(1e-9, self.cfg.fff_find_fight_rate),
                        self.lr_min)
            return max(self.lr_min,
                       self.lr_min + (start - self.lr_min)
                       * math.exp(-self.cfg.fff_fight_decay * prog))

        if self.warm_active:
            t = step - self.warm_start
            peak = float(self.warm_peak if self.warm_peak is not None else cur["peak"])
            if t < self.warm_steps:
                return max(self.lr_min, self._warmup(t, self.warm_steps, peak))
            self.anchor = step
            self.warm_active = False
            self.warm_peak = None
            self.warm_decay = True
            return max(self.lr_min, peak)

        t = step - self.anchor
        if t >= cur["steps"] and self.idx < len(self.cycles) - 1:
            self.idx += 1
            self.anchor = step
            cur = self.cycles[self.idx]
            t = 0
        n_warm = max(1, int(round(cur["steps"] * self.cfg.fff_warmup_ratio)))
        if t < n_warm and not self.warm_decay:
            return max(self.lr_min, self._warmup(t, n_warm, cur["peak"]))
        return self._cosine(t, cur)


class FffScheduler:
    """Mode controller and LR schedule for one model."""

    def __init__(self, cfg: "Cfg", lr_init: float, max_epochs: int, tag: str = ""):
        self.cfg = cfg
        self.tag = f" [{tag}]" if tag else ""
        self.max_epochs = int(max(1, max_epochs))
        self.sched = CosineRestarts(cfg, lr_init, self.max_epochs)
        self.st = FffState()
        self.noise = NoiseTracker(cfg.fff_noise_window)
        self.recent = deque(maxlen=int(max(2, cfg.fff_vol_window)))
        # moving-mean window for the triggers and the Fight test
        self.K_FAST = int(max(1, cfg.fff_improve_window))
        self.fast = deque(maxlen=self.K_FAST)
        self.hits = deque(maxlen=int(max(2, cfg.fff_super_window)))
        self.log_kappa = 0.0                    # kappa = 1 at the start
        self.p_entry = max(1e-4, cfg.fff_target_fights / 1000.0)
        self.watchdog = int(round(cfg.fff_watchdog / self.p_entry))
        # patience scaled from the repo's 500 of 20000 epochs
        self.patience = (int(cfg.fff_patience) if cfg.fff_patience > 0
                         else max(50, int(round(self.max_epochs * 500 / 20000))))
        self.history: list = []
        self._lr = float(lr_init)
        entry = (f"noise-adaptive (App. C 2c): sigma over {cfg.fff_noise_window} epochs, "
                 f"log kappa += {cfg.fff_rm_eta:g} (1[entry] - {self.p_entry:g}), "
                 f"watchdog {self.watchdog} Find epochs, Fight improvement = "
                 f"{self.K_FAST}-epoch mean below its minimum by "
                 f"{cfg.fff_improve_margin:g} sigma/sqrt({self.K_FAST})"
                 if cfg.fff_adapt else "fixed relative thresholds (App. D)")
        log(f"FFF{self.tag}: peak LR {lr_init:g}, floor {self.sched.lr_min:g}, "
            f"{len(self.sched.cycles)} cosine cycles, patience {self.patience}, "
            f"protection {cfg.fff_protect:g}; entry {entry}")

    # learning rate
    @property
    def finished(self) -> bool:
        return self.st.finished

    @property
    def kappa(self) -> float:
        """Common multiplier of the three fight-entry thresholds."""
        return float(np.exp(self.log_kappa))

    def multiplier(self) -> float:
        # Super-Fight scales the Fight LR by m_sf
        if self.st.mode == "fight" and self.st.is_super:
            return self.cfg.fff_super_boost
        return 1.0

    def lr(self, epoch: int) -> float:
        base = float(self.sched.lr(int(epoch), self.st))
        self._lr = max(base * self.multiplier(), self.sched.lr_min)
        return self._lr

    # mode transitions
    def _enter_fight(self, epoch: int, why: str) -> None:
        st = self.st
        st.mode = "fight"
        st.no_improve = 0
        st.cooldown = self.cfg.fff_cooldown
        st.fight_count += 1
        st.fight_entry_lr = self._lr
        st.is_super = False
        st.super_len = 0
        st.vol_strikes = 0
        st.fight_start = epoch
        st.find_len = 0
        self.hits.clear()
        self.recent.clear()
        log(f"FFF{self.tag}: epoch {epoch} FIND to FIGHT ({why})")

    def _check_super(self, epoch: int) -> None:
        c, st = self.cfg, self.st
        if st.is_super:
            st.super_len += 1
            if c.fff_super_max > 0 and st.super_len > c.fff_super_max:
                st.is_super = False
                st.super_len = 0
                log(f"FFF{self.tag}: super-fight ended after {c.fff_super_max} epochs")
            return
        if len(self.hits) < self.hits.maxlen:
            return
        rate = sum(self.hits) / len(self.hits)
        if rate >= c.fff_super_thresh:
            st.is_super = True
            st.super_len = 1
            log(f"FFF{self.tag}: super-fight (hit rate {rate:.2f})")

    # entry rule
    def _entry_repo(self, epoch, loss, rel_drop, raw_best):
        """The repo's fixed relative thresholds (--fff-no-adapt)."""
        c, st = self.cfg, self.st
        prog = min(1.0, epoch / self.max_epochs)
        drop_bar = c.fff_drop_start - (c.fff_drop_start - c.fff_drop_end) * prog
        vol_bar = c.fff_vol_start - (c.fff_vol_start - c.fff_vol_end) * prog
        self.recent.append(loss)
        if len(self.recent) == self.recent.maxlen:
            a = np.asarray(self.recent, dtype=np.float64)
            cv = float(a.std() / (abs(a.mean()) + 1e-12))
            st.vol_strikes = st.vol_strikes + 1 if cv > vol_bar else 0
        if c.fff_best_entry and raw_best:
            return "new best (repo rule)"
        if rel_drop >= drop_bar:
            return f"sharp drop {rel_drop:.4f} >= {drop_bar:.4f}"
        if st.vol_strikes >= c.fff_vol_patience:
            return "volatility (repo rule)"
        return ""

    def _entry_closed_loop(self, stats):
        """Noise-unit triggers against kappa-scaled thresholds, watchdog and kappa update."""
        c, st = self.cfg, self.st
        drop_z, best_z, vol_r = stats
        b = self.kappa
        if vol_r == vol_r:
            st.vol_strikes = (st.vol_strikes + 1
                              if vol_r >= b * c.fff_vol_kappa else 0)
        why = ""
        if c.fff_best_entry and best_z == best_z and best_z >= b * c.fff_best_z:
            why = f"new best, {best_z:.2f} sd >= {b * c.fff_best_z:.2f}"
        elif drop_z == drop_z and drop_z >= b * c.fff_drop_z:
            why = f"sharp drop, {drop_z:.2f} sd >= {b * c.fff_drop_z:.2f}"
        elif st.vol_strikes >= c.fff_vol_patience:
            why = f"volatility, {vol_r:.2f} >= {b * c.fff_vol_kappa:.2f} x{c.fff_vol_patience}"
        elif st.find_len >= self.watchdog:
            why = f"watchdog, {st.find_len} quiet FIND epochs"
        # Robbins-Monro step on log kappa
        self.log_kappa += c.fff_rm_eta * ((1.0 if why else 0.0) - self.p_entry)
        if c.fff_gain_min > 0:                   # optional bounds, off by default
            self.log_kappa = max(self.log_kappa, float(np.log(c.fff_gain_min)))
        if c.fff_gain_max > 0:
            self.log_kappa = min(self.log_kappa, float(np.log(c.fff_gain_max)))
        return why

    # main update
    def observe(self, loss: float, epoch: int) -> bool:
        """Feed one epoch's loss. Returns True once the run should stop."""
        c, st = self.cfg, self.st
        if st.finished:
            return True
        self.noise.add(loss)
        self.fast.append(float(loss))
        fast = float(np.mean(self.fast))
        prev = loss if st.ema_loss == float("inf") else st.ema_loss
        rel_drop = (prev - loss) / (abs(prev) + 1e-12)
        st.ema_loss = c.fff_ema_beta * prev + (1.0 - c.fff_ema_beta) * loss
        if st.cooldown > 0:
            st.cooldown -= 1

        raw_best = bool(loss < st.best_loss)
        if raw_best:
            st.best_loss = float(loss)

        # noise-unit statistics
        sd = self.noise.sigma()
        ready = sd == sd and sd > 0 and len(self.fast) == self.K_FAST
        drop_z = best_z = vol_r = float("nan")
        prev_best_fast = st.best_fast
        if ready:
            k, bt = self.K_FAST, c.fff_ema_beta
            drop_z = (prev - fast) / (sd * np.sqrt(1.0 / k + (1 - bt) / (1 + bt)))
            if prev_best_fast < float("inf"):
                best_z = (prev_best_fast - fast) / (sd / np.sqrt(k))
        if len(self.fast) == self.K_FAST and fast < st.best_fast:
            st.best_fast = fast
        # Fight improvement: moving mean below its minimum by margin * sigma / sqrt(window)
        improved = ((best_z == best_z and best_z >= c.fff_improve_margin)
                    if ready else raw_best)

        why = ""
        protecting = epoch < self.max_epochs * c.fff_protect
        if not protecting:
            if st.mode == "fight":
                st.no_improve = 0 if improved else st.no_improve + 1

            if st.mode == "find":
                if ready and c.fff_adapt:
                    self.recent.append(loss)
                    if len(self.recent) == self.recent.maxlen:
                        a = np.asarray(self.recent, dtype=np.float64)
                        vol_r = float(a.std() / sd - 1.0)
                if st.flee_count >= c.fff_stop_after:
                    st.finished = True
                    log(f"FFF{self.tag}: stop condition reached "
                        f"({st.flee_count} flee events)")
                elif st.cooldown == 0:
                    if c.fff_adapt:
                        if ready:
                            st.find_len += 1
                            why = self._entry_closed_loop((drop_z, best_z, vol_r))
                    else:
                        why = self._entry_repo(epoch, loss, rel_drop, raw_best)
                    if why:
                        self._enter_fight(epoch, why)

            elif st.mode == "fight":
                self.hits.append(improved)
                self._check_super(epoch)
                if st.no_improve >= self.patience and st.cooldown == 0:
                    st.mode = "flee"
                    st.cooldown = c.fff_cooldown
                    st.flee_count += 1
                    st.is_super = False
                    st.super_len = 0
                    length = max(1, epoch - (st.fight_start
                                             if st.fight_start >= 0 else epoch))
                    st.flee_left = max(1, int(np.ceil(length * c.fff_warmup_ratio)))
                    log(f"FFF{self.tag}: epoch {epoch} FIGHT to FLEE "
                        f"(fight_len={length}, flee={st.flee_left})")

            elif st.mode == "flee":
                st.flee_left -= 1
                if st.flee_left <= 0 and st.cooldown == 0:
                    st.mode = "find"
                    st.no_improve = 0
                    st.cooldown = c.fff_cooldown
                    st.ema_loss = loss
                    st.vol_strikes = 0
                    st.find_len = 0
                    self.recent.clear()
                    log(f"FFF{self.tag}: epoch {epoch} FLEE to FIND")

        b = self.kappa
        self.history.append({
            "epoch": epoch, "loss": loss, "fast": fast, "lr": self._lr,
            "mode": st.mode, "super_fight": int(st.is_super), "ema": st.ema_loss,
            "noise_sigma": sd, "drop_z": drop_z, "best_z": best_z, "vol_r": vol_r,
            "kappa": b, "bar_mult": b,
            "drop_bar": b * c.fff_drop_z, "best_bar": b * c.fff_best_z,
            "vol_bar": b * c.fff_vol_kappa, "entry": why,
            "fights": st.fight_count, "flees": st.flee_count,
            "no_improve": st.no_improve, "best_fast": st.best_fast,
            "protected": int(protecting),
        })
        return st.finished

    # io
    def finalize(self, out_dir: Path, name: str = "fff") -> None:
        if not self.history:
            return
        df = pd.DataFrame(self.history)
        df.to_csv(out_dir / f"{name}_history.csv", index=False)
        colours = {"find": "#1976d2", "fight": "#c62828", "flee": "#f9a825"}
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        ep = df["epoch"].to_numpy()
        mode = df["mode"].to_numpy()
        start = 0
        for i in range(1, len(mode) + 1):
            if i == len(mode) or mode[i] != mode[start]:
                for ax in (a1, a2):
                    ax.axvspan(ep[start], ep[i - 1] + 1,
                               color=colours.get(mode[start], "0.8"), alpha=0.12, lw=0)
                start = i
        a1.plot(ep, df["lr"], color="0.15", lw=1.2)
        a1.set_yscale("log")
        a1.set_ylabel("learning rate")
        a1.set_title(f"FFF schedule -- {self.st.fight_count} fights "
                     f"(blue=find, red=fight, amber=flee)", fontsize=11)
        a1.grid(alpha=0.3)
        for col, bar, colr, lab in (("drop_z", "drop_bar", "#2e7d32", "drop z"),
                                    ("best_z", "best_bar", "#1565c0", "best z"),
                                    ("vol_r", "vol_bar", "#6a1b9a", "vol excess")):
            a2.plot(ep, df[col], lw=0.6, color=colr, alpha=0.55, label=lab)
            a2.plot(ep, df[bar], lw=1.4, color=colr, ls="--")
        entries = df[df["entry"].astype(str).str.len() > 0]
        a2.scatter(entries["epoch"], np.zeros(len(entries)), marker="v",
                   color="#c62828", s=26, zorder=5, label="entry")
        a2.set_xlabel("SPSA epoch")
        a2.set_ylabel("noise-sigma units (dashed = bar)")
        hi = np.nanpercentile(df[["drop_bar", "best_bar"]].to_numpy(dtype=float), 98)
        a2.set_ylim(-3, max(4.0, float(hi) * 1.6))
        a2.legend(fontsize=7, ncol=4, loc="upper right")
        a2.grid(alpha=0.3)
        plt.tight_layout()
        fig.savefig(out_dir / f"{name}_schedule.png", dpi=125, bbox_inches="tight")
        plt.close(fig)
        log(f"FFF{self.tag}: {self.st.fight_count} fights, {self.st.flee_count} flees, "
            f"kappa {self.kappa:.3g}, LR {self._lr:g}")

    def state(self) -> dict:
        return {
            "st": asdict(self.st),
            "sched": {k: getattr(self.sched, k) for k in
                      ("idx", "anchor", "warm_active", "warm_start", "warm_steps",
                       "warm_peak", "warm_decay", "fight_active", "fight_start",
                       "fight_entry_lr")},
            "cycles": self.sched.cycles, "noise": self.noise.state(),
            "recent": list(self.recent), "fast": list(self.fast),
            "hits": list(self.hits), "log_kappa": self.log_kappa,
            "history": self.history, "lr": self._lr,
        }

    def load_state(self, s: dict) -> None:
        self.st = FffState(**s["st"])
        for k, v in s["sched"].items():
            setattr(self.sched, k, v)
        self.sched.cycles = s["cycles"]
        self.noise.load(s["noise"])
        self.recent = deque(s["recent"], maxlen=self.recent.maxlen)
        self.fast = deque(s.get("fast", []), maxlen=self.K_FAST)
        self.hits = deque(s["hits"], maxlen=self.hits.maxlen)
        self.log_kappa = float(s.get("log_kappa", s.get("log_b", 0.0)))
        self.history = s["history"]
        self._lr = s["lr"]


def make_fff(cfg: "Cfg", lr_init: float, tag: str):
    return FffScheduler(cfg, lr_init, cfg.epochs, tag) if cfg.fff else None



# --- 12. MMD losses ---

def _rbf_mean(A: np.ndarray, B: np.ndarray, gamma: float) -> float:
    a2 = np.sum(A * A, axis=1)
    b2 = np.sum(B * B, axis=1)
    d2 = np.maximum(a2[:, None] + b2[None, :] - 2.0 * A @ B.T, 0.0)
    return float(np.exp(-gamma * d2).mean())


def mmd(P: np.ndarray, Q: np.ndarray, sigma: float) -> float:
    g = 1.0 / (2.0 * sigma ** 2)
    return _rbf_mean(P, P, g) - 2.0 * _rbf_mean(P, Q, g) + _rbf_mean(Q, Q, g)


def mmd_loss_model1(class_idx: np.ndarray, contexts: np.ndarray,
                    dist_map: np.ndarray, sigma: float) -> float:
    """Model-1 MMD between last-step classes and the per-context target distribution."""
    B, S = class_idx.shape
    K = dist_map.shape[1]
    P = np.eye(K, dtype=np.float32)[class_idx.reshape(-1)]
    Q = np.repeat(dist_map[contexts].astype(np.float32), S, axis=0)
    return float(max(0.0, mmd(P, Q, sigma)))


def gap_matching_mmd(gen0: np.ndarray, gen1: np.ndarray,
                     real0: np.ndarray, real1: np.ndarray, target: float,
                     sigma: float, lam: float, k: float):
    """Model-3 Gap-Matching MMD; returns (total, L0, L1)."""
    l0 = mmd(gen0, real0, sigma) + lam * (mmd(gen0, real1, sigma) - target) ** 2
    l1 = mmd(gen1, real1, sigma) + lam * (mmd(gen1, real0, sigma) - target) ** 2
    arr = np.array([k * l0, k * l1], dtype=np.float64)
    total = float((arr.max() + np.log(np.exp(arr - arr.max()).sum())) / k)
    return total, float(l0), float(l1)


# --- 13. Metrics ---

def _bin(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a) > 0.5).astype(np.float32)


def _sqrtm(a: np.ndarray) -> np.ndarray:
    """scipy.linalg.sqrtm with or without the old disp keyword."""
    try:
        out = linalg.sqrtm(a, disp=False)
    except TypeError:
        out = linalg.sqrtm(a)
    return out[0] if isinstance(out, tuple) else out


def metric_bfd(real, gen, eps=1e-6) -> float:
    r, g = _bin(real), _bin(gen)
    m1, m2 = r.mean(0), g.mean(0)
    s1 = np.cov(r, rowvar=False) + np.eye(r.shape[1]) * eps
    s2 = np.cov(g, rowvar=False) + np.eye(g.shape[1]) * eps
    diff = m1 - m2
    cov_m = _sqrtm(s1.dot(s2))
    if np.isnan(cov_m).any():
        cov_m = _sqrtm(s1.dot(s2) + np.eye(s1.shape[0]) * eps)
    if np.iscomplexobj(cov_m):
        cov_m = cov_m.real
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * np.trace(cov_m))


def metric_hamming_diversity(s0: np.ndarray, s1: np.ndarray) -> float:
    """Mean pairwise Hamming distance within each class, in % of the 49 pixels."""
    divs = []
    for s in (s0, s1):
        b = _bin(s)
        if len(b) < 2:
            continue
        d = cdist(b, b, metric="hamming")
        divs.append(float(d[np.triu_indices(len(b), k=1)].mean() * 100))
    return float(np.mean(divs)) if divs else float("nan")


def metric_uniqueness(gen) -> float:
    packed = np.packbits(_bin(gen).astype(np.uint8), axis=1)
    return float(len({r.tobytes() for r in packed}) / len(packed) * 100)


def metric_novelty(real, gen) -> float:
    to_set = lambda a: {r.tobytes() for r in np.packbits(_bin(a).astype(np.uint8), axis=1)}
    real_s = to_set(real)
    gp = np.packbits(_bin(gen).astype(np.uint8), axis=1)
    return float(sum(1 for r in gp if r.tobytes() not in real_s) / len(gp) * 100)


def metric_recall(real, gen, k=5, n=500, rng=None) -> float:
    rng = rng or np.random.default_rng(0)
    rb, gb = _bin(real), _bin(gen)
    nr, ng = min(n, len(rb)), min(n, len(gb))
    R = rb[rng.choice(len(rb), nr, replace=False)]
    G = gb[rng.choice(len(gb), ng, replace=False)]
    rr = cdist(R, R, metric="hamming") * rb.shape[1]
    rg = cdist(R, G, metric="hamming") * rb.shape[1]
    return float(np.mean(rg.min(axis=1) <= np.sort(rr, axis=1)[:, k]) * 100)


def metric_nn_class_acc(real, real_lbl, gen0, gen1, k=5, n=1000, rng=None) -> float:
    """Conditioning accuracy from the k nearest real images; chance is 50%."""
    rng = rng or np.random.default_rng(0)
    R = _bin(real)
    lab = np.asarray(real_lbl)
    hits = []
    for gen, want in ((gen0, 0), (gen1, 1)):
        G = _bin(gen)
        if len(G) > n:
            G = G[rng.choice(len(G), n, replace=False)]
        d = cdist(G, R, metric="hamming")
        nn = np.argsort(d, axis=1)[:, :k]
        vote = (lab[nn].mean(axis=1) > 0.5).astype(int)
        hits.append(vote == want)
    return float(np.concatenate(hits).mean() * 100)


def score_samples(real_imgs, cnn, s0: np.ndarray, s1: np.ndarray,
                  prefix: str = "", seed: int = 0) -> dict:
    """Every generative metric for one pair of label-conditioned sample sets."""
    gen = np.concatenate([s0, s1])
    lbl = np.array([0] * len(s0) + [1] * len(s1))
    out = {}
    if cnn is not None and cnn.state is not None:
        p = cnn.prob(gen)
        key = ("CNN_Acc" if prefix == "raw_" else
               "SelfScore_NOT_ACCURACY")   # circular: the CNN chose these samples
        out[prefix + key] = float(np.mean((p > 0.5).astype(int) == lbl) * 100)
    nov = metric_novelty(real_imgs, gen)
    rec = metric_recall(real_imgs, gen, rng=np.random.default_rng(seed))
    out.update({
        prefix + "BFD": metric_bfd(real_imgs, gen),
        prefix + "Uniqueness": metric_uniqueness(gen),
        prefix + "HammingDiv": metric_hamming_diversity(s0, s1),
        prefix + "Novelty": nov,
        prefix + "Recall": rec,
        prefix + "HMean": 2 * rec * nov / (rec + nov + 1e-9),
    })
    return out


def timeseries_metrics(df: pd.DataFrame, rate_col: str, segment: str) -> dict | None:
    """Long/cash strategy metrics from the predicted rate column."""
    d = df.dropna(subset=[rate_col, "Actual_Rate", "Prev_Actual"])
    if len(d) < 10:
        return None
    act = d["Actual_Rate"].to_numpy(dtype=float)     # percent
    pred = d[rate_col].to_numpy(dtype=float)         # percent
    pos = (pred > 0).astype(float)                   # hold asset, else cash
    strat = pos * (act / 100.0)
    cum = np.cumprod(1.0 + strat)
    sharpe = (strat.mean() * 252) / (strat.std() * np.sqrt(252)) if strat.std() else 0.0
    ic = float(np.corrcoef(act, pred)[0, 1]) if np.std(pred) > 1e-12 else 0.0
    return {
        "Segment": segment,
        "Return(%)": float((cum[-1] - 1.0) * 100),
        "Sharpe": float(sharpe),
        "MDD(%)": float((cum / np.maximum.accumulate(cum) - 1.0).min() * 100),
        "MAE(Rate)": float(np.mean(np.abs(act - pred))),
        "RMSE(Rate)": float(np.sqrt(np.mean((act - pred) ** 2))),
        "DA(%)": float(np.mean(np.sign(act) == np.sign(pred)) * 100),
        "IC": ic,
        "n": int(len(d)),
    }


# --- 14. KDE stack and animation ---

def kde_stack(images: np.ndarray, size: int = 500, scale: float = 60.0,
              sigma: float = 22.5, gamma: float = 4.0) -> np.ndarray:
    """Centre-of-mass aligned KDE stack."""
    canvas = np.zeros((size, size), dtype=np.float32)
    c = size / 2.0
    imgs = np.asarray(images, dtype=np.float32).reshape(len(images), 7, 7)
    ys, xs = [], []
    for m2 in imgs:
        if m2.sum() == 0:
            continue
        cy, cx = ndimage.center_of_mass(m2)
        if np.isnan(cy) or np.isnan(cx):
            continue
        active = np.argwhere(m2 > 0.5)
        if len(active) == 0:
            continue
        ys.append(c + (active[:, 0] - cy) * scale)
        xs.append(c + (active[:, 1] - cx) * scale)
    if not ys:
        return canvas
    yy = np.rint(np.concatenate(ys)).astype(np.int64)
    xx = np.rint(np.concatenate(xs)).astype(np.int64)
    keep = (yy >= 0) & (yy < size) & (xx >= 0) & (xx < size)
    np.add.at(canvas, (yy[keep], xx[keep]), 1.0)
    canvas = ndimage.gaussian_filter(canvas, sigma=sigma, mode="constant")
    if canvas.max() > 0:
        canvas = np.power(canvas / canvas.max(), gamma)
    return canvas


def save_frame_pair(kde0, kde1, epoch, loss, path: Path, subtitle: str = "") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 5))
    head = f"HQRNN model 3 - epoch {epoch}"
    if loss is not None and loss == loss:
        head += f" | MMD {loss:.5f}"
    fig.suptitle(head + (f"\n{subtitle}" if subtitle else ""),
                 fontsize=12, fontweight="bold")
    for ax, kde, d in zip(axes, (kde0, kde1), (0, 1)):
        ax.imshow(kde, cmap="Greys_r", vmin=0, vmax=1)
        ax.set_title(f"Digit {d}", fontsize=11)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def animate(frames: list, out_base: Path, fps: int = 6, make_mp4: bool = True) -> list:
    """Write PNG frames as a GIF and, when a writer is available, an MP4."""
    written = []
    if not frames:
        return written
    try:
        from PIL import Image
        imgs = [Image.open(f).convert("RGB") for f in frames]
        w = min(i.width for i in imgs)
        h = min(i.height for i in imgs)
        imgs = [i.resize((w, h)) for i in imgs]
        gif = out_base.with_suffix(".gif")
        imgs[0].save(gif, save_all=True, append_images=imgs[1:],
                     duration=int(1000 / max(fps, 1)), loop=0, optimize=False)
        written.append(gif)
    except Exception as exc:  # noqa: BLE001
        log(f"GIF failed: {exc}")

    if make_mp4:
        try:
            import matplotlib.animation as manim
            from PIL import Image
            imgs = [np.asarray(Image.open(f).convert("RGB")) for f in frames]
            fig = plt.figure(figsize=(imgs[0].shape[1] / 100, imgs[0].shape[0] / 100),
                             dpi=100)
            ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
            im = ax.imshow(imgs[0])
            ani = manim.FuncAnimation(
                fig, lambda i: (im.set_data(imgs[i]),), frames=len(imgs), interval=1000 / fps)
            mp4 = out_base.with_suffix(".mp4")
            ani.save(mp4, writer=manim.FFMpegWriter(fps=fps))
            plt.close(fig)
            written.append(mp4)
        except Exception as exc:  # noqa: BLE001
            log(f"MP4 skipped ({exc.__class__.__name__}); GIF was still written")
    return written


def resolve_zz_mode(cfg: Cfg, backend) -> str:
    """Return "folded" when native fractional RZZ is available, else "free"."""
    if cfg.zz_angle in ("free", "folded"):
        return cfg.zz_angle
    if backend is None:
        return "free"
    try:
        if "rzz" in backend.target.operation_names:
            log("native fractional RZZ available, ZZ angles parameterised into [0, pi/2]")
            return "folded"
    except Exception:
        pass
    return "free"


# --- 15. Model 1 (S&P 500, teacher forcing) ---

def load_snp_dates(config) -> np.ndarray:
    ds = config.dataset_cfg
    df = pd.read_csv(ds.csv_path)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
    start = pd.to_datetime(f"{ds.start_year}-{ds.start_month:02d}-{ds.start_day:02d}")
    df = df[df["Date"] >= start].reset_index(drop=True)
    if ds.total_days is not None:
        df = df.head(ds.total_days + config.model_cfg.seq_len + 1)
    return df["Date"].values


class Model1:
    name = "model1"

    def __init__(self, cfg: Cfg, out_dir: Path, backend, kind: str, shared=None):
        from hqrnn.config.base import Config, ExperimentConfig
        from hqrnn.data_handler.snp import SnpDataHandler

        cfg = resolve_cfg(cfg, 1)      # resolve "auto" options for model 1
        self.cfg = cfg
        self.dir = out_dir / "model1"
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        (self.dir / "predictions").mkdir(parents=True, exist_ok=True)

        config = Config(model=1)
        config.exp_cfg = ExperimentConfig(loss_function="mmd", collapse_type="hard",
                                          learning_mode="teacher_forcing")
        config.model_cfg.depth = cfg.depth1
        self.config = config
        mc = config.model_cfg
        self.n_D, self.n_H, self.seq_len, self.depth = mc.n_D, mc.n_H, mc.seq_len, mc.depth

        # `shared` reuses the data handler across ablation arms
        if shared is not None and "handler" in shared:
            self.handler, self.dates = shared["handler"], shared["dates"]
        else:
            self.handler = SnpDataHandler(config)
            self.dates = load_snp_dates(config)
            if shared is not None:
                shared["handler"], shared["dates"] = self.handler, self.dates

        self.X_train = np.asarray(self.handler.X_train, dtype=np.float64)
        self.X_all = np.concatenate(
            [np.asarray(self.handler.X_train), np.asarray(self.handler.X_test)], axis=0
        ).astype(np.float64)
        self.C_train = np.asarray(self.handler.context_assignments_train, dtype=np.int64)
        self.dist_map = np.asarray(self.handler.dist_map, dtype=np.float64)
        self.S = float(self.handler.S)
        self.M = 2 ** (self.n_D - 1)
        self.train_size = int(self.handler.train_size)
        log(f"model1: {len(self.X_all)} windows "
            f"({self.train_size} train / {len(self.X_all) - self.train_size} test), "
            f"{self.dist_map.shape[0]} contexts")

        self.topo = make_topology(cfg.topology, self.n_D, self.n_H,
                                  cfg.line_pattern, backend)
        rows = list(range(self.seq_len)) if cfg.m1_record_all_rows else [self.seq_len - 1]
        self.pred_reg = f"row{self.seq_len - 1}"
        qc, pv = build_circuit(self.topo, self.depth, self.seq_len,
                               use_reset=True, use_encoding=True, record_rows=rows,
                               entangler=cfg.entangler, final_u3=cfg.final_u3,
                               label_gate=cfg.label_gate)
        self.logical_depth = qc.depth()
        self.tqc, self.layout, self.noise_model, self.used_opt_level = transpile_once(
            qc, backend, cfg, self.topo, kind, pv)
        self.zz_mode = resolve_zz_mode(cfg, backend)
        self.binder = Binder(self.tqc, pv, self.zz_mode)

        rng = np.random.default_rng(cfg.seed)
        self.params = init_params(self.depth, self.topo.n_total, self.topo.n_edges,
                                  self.n_H, 1, rng,
                                  len(final_layer_positions(self.topo, cfg.final_u3)))
        if cfg.load_params:
            self.params = load_saved_params(cfg, "model1", self.params)
        self.rng = rng
        self.opt = NumpyAdam(lr=cfg.m1_lr, clip_norm=cfg.clip_norm,
                             weight_decay=cfg.weight_decay)
        self.fff = make_fff(cfg, cfg.m1_lr, "model1")
        self.best_params = deepcopy(self.params)
        self.best_loss = float("inf")
        self.loss_history: list = []
        self.metrics_history: list = []
        self.frames: list = []
        self._pending = None
        log(f"model1: topology={self.topo.kind} [{self.topo.describe()}], "
            f"{self.topo.n_edges} RZZ edges in {len(self.topo.layers)} layers, "
            f"{n_trainable(self.params)} trainable parameters, "
            f"logical depth={self.logical_depth}")

    # training
    def train_pubs(self, epoch: int):
        idx = self.rng.choice(len(self.X_train),
                              min(self.cfg.m1_batch, len(self.X_train)), replace=False)
        Xb, Cb = self.X_train[idx], self.C_train[idx]
        B, M = len(idx), self.cfg.spsa_avg
        deltas, rows, encs = [], [], []
        for _ in range(M):
            d = sample_rademacher(self.params, self.rng)
            deltas.append(d)
            rows += [perturb(self.params, d, +1.0, self.cfg.m1_c)] * B
            rows += [perturb(self.params, d, -1.0, self.cfg.m1_c)] * B
            encs += list(Xb) + list(Xb)
        vals = self.binder.values(rows, [0] * len(rows), encs)
        self._pending = (deltas, Cb, B)
        return [(self.tqc, vals, self.cfg.m1_shots)]

    def train_consume(self, epoch: int, datas: list):
        deltas, Cb, B = self._pending
        cls = bits_to_class(decode_register(datas[0], self.pred_reg, self.n_D), self.n_D)
        sigma = self.cfg.mmd_sigma1
        grads = {k: np.zeros_like(np.asarray(v, dtype=np.float64))
                 for k, v in self.params.items()}
        losses = []
        for m, delta in enumerate(deltas):
            o = 2 * B * m
            l_plus = mmd_loss_model1(cls[o:o + B], Cb, self.dist_map, sigma)
            l_minus = mmd_loss_model1(cls[o + B:o + 2 * B], Cb, self.dist_map, sigma)
            losses.append(0.5 * (l_plus + l_minus))
            scale = (l_plus - l_minus) / (2.0 * self.cfg.m1_c)
            for k in grads:
                grads[k] += scale * np.asarray(delta[k]) / len(deltas)
        loss = float(np.mean(losses))
        self.loss_history.append(loss)
        if loss < self.best_loss:
            self.best_loss = loss
            self.best_params = deepcopy(self.params)
        # LR from the epoch-start state, mode update from this epoch's loss
        lr = self.fff.lr(epoch) if self.fff else None
        self.params = self.opt.update(self.params, grads, lr=lr)
        if self.fff:
            self.fff.observe(loss, epoch)
        return loss

    # evaluation
    def eval_pubs(self, epoch: int):
        n = len(self.X_all)
        vals = self.binder.values([self.params] * n, [0] * n, list(self.X_all))
        return [(self.tqc, vals, self.cfg.m1_pred_shots)]

    def eval_consume(self, epoch: int, datas: list):
        bits = decode_register(datas[0], self.pred_reg, self.n_D)   # (200, shots, n_D)
        idx = bits_to_class(bits, self.n_D).astype(np.float64)
        rates = ((idx / (self.M - 0.5)) - 1.0) * self.S              # fractions
        df = self.build_df(rates)
        csv = self.dir / "predictions" / f"predictions_epoch_{epoch:04d}.csv"
        df.to_csv(csv, index=False)
        np.save(self.dir / "predictions" / f"rates_epoch_{epoch:04d}.npy", rates)

        row = {"epoch": epoch,
               "loss": self.loss_history[-1] if self.loss_history else np.nan}
        for seg, sub in (("all", df), ("train", df[df.Split == "train"]),
                         ("test", df[df.Split == "test"])):
            m = timeseries_metrics(sub, "Pred_Rate", seg)
            if m:
                for k, v in m.items():
                    if k != "Segment":
                        row[f"{seg}_{k}"] = v
        self.metrics_history.append(row)
        frame = self.dir / "frames" / f"epoch_{epoch:04d}.png"
        self.plot_curve(df, frame, epoch)
        self.frames.append(frame)
        return row

    def build_df(self, rates: np.ndarray) -> pd.DataFrame:
        """rates: (n_windows, n_shots) sampled rates as fractions."""
        n = rates.shape[0]
        ov = np.asarray(self.handler.original_values, dtype=np.float64)
        prev_actual = ov[self.seq_len: self.seq_len + n]
        actual = ov[self.seq_len + 1: self.seq_len + n + 1]
        actual_rate = (actual - prev_actual) / prev_actual * 100.0

        agg_mean = rates.mean(axis=1) * 100.0                      # percent
        up = (rates > 0).sum(axis=1)
        down = (rates < 0).sum(axis=1)
        agg_up_ratio = up / rates.shape[1]                          # e.g. 2 of 10 up gives 0.2
        agg_sign_vote = (up - down) / rates.shape[1]
        chosen = {"mean": agg_mean, "up_ratio": agg_up_ratio,
                  "sign_vote": agg_sign_vote}[self.cfg.m1_aggregate]

        base = prev_actual[0]
        pred_value = base * np.cumprod(1.0 + chosen / 100.0)
        dates = (pd.to_datetime(self.dates[self.seq_len + 1: self.seq_len + n + 1])
                 if len(self.dates) >= self.seq_len + n + 1 else pd.NaT)
        return pd.DataFrame({
            "Day": np.arange(1, n + 1),
            "Date": dates,
            "Split": np.where(np.arange(n) < self.train_size, "train", "test"),
            "Prev_Actual": prev_actual,
            "Actual_Value": actual,
            "Actual_Rate": actual_rate,
            "HQRNN_Value": pred_value,
            "Pred_Rate": chosen,
            "Pred_Rate_mean": agg_mean,
            "Pred_Rate_up_ratio": agg_up_ratio,
            "Pred_Rate_sign_vote": agg_sign_vote,
            "Pred_Rate_std": rates.std(axis=1) * 100.0,
            "n_up": up,
            "n_down": down,
        })

    def plot_curve(self, df: pd.DataFrame, path: Path, epoch: int) -> None:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
        fig.suptitle(
            f"HQRNN model 1 (S&P 500) - epoch {epoch} | "
            f"{self.cfg.m1_pred_shots} inferences/date, aggregate={self.cfg.m1_aggregate}",
            fontsize=13, fontweight="bold")
        d = df["Day"].to_numpy()
        ax1.plot(d, df["Actual_Value"], color="0.45", lw=2.2, label="Actual")
        ax1.plot(d, df["HQRNN_Value"], color="firebrick", lw=1.6, label="HQRNN")
        ax1.axvline(self.train_size, color="r", ls=":", lw=1.6, label="train/test split")
        ax1.set_ylabel("Open value"); ax1.legend(loc="upper left"); ax1.grid(alpha=0.35)
        ax2.plot(d, df["Actual_Rate"], color="0.45", lw=1.2, label="Actual rate (%)")
        ax2.plot(d, df["Pred_Rate"], color="firebrick", lw=1.1, label="Predicted rate (%)")
        ax2.axvline(self.train_size, color="r", ls=":", lw=1.6)
        ax2.axhline(0.0, color="k", lw=0.7, alpha=0.5)
        ax2.set_xlabel("Day"); ax2.set_ylabel("Daily rate (%)")
        ax2.legend(loc="upper left"); ax2.grid(alpha=0.35)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)

    # finalisation
    def finalize(self) -> None:
        if self.fff:
            self.fff.finalize(self.dir)
        if self.loss_history:
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.plot(self.loss_history, lw=1.0, color="steelblue")
            ax.set_xlabel("SPSA epoch"); ax.set_ylabel("MMD loss")
            ax.set_title("Model 1 SPSA loss"); ax.grid(alpha=0.3)
            plt.tight_layout()
            fig.savefig(self.dir / "spsa_loss_curve.png", dpi=120)
            plt.close(fig)
            pd.DataFrame({"epoch": np.arange(len(self.loss_history)),
                          "loss": self.loss_history}).to_csv(
                self.dir / "loss_history.csv", index=False)
        if self.metrics_history:
            mh = pd.DataFrame(self.metrics_history)
            mh.to_csv(self.dir / "metrics_history.csv", index=False)
            for col, lbl in (("test_DA(%)", "Directional accuracy, test (%)"),
                             ("test_MAE(Rate)", "MAE of rate, test"),
                             ("test_Return(%)", "Return, test (%)")):
                if col in mh:
                    fig, ax = plt.subplots(figsize=(9, 3.4))
                    ax.plot(mh["epoch"], mh[col], "o-", ms=3, color="darkgreen")
                    ax.set_xlabel("epoch"); ax.set_ylabel(lbl); ax.grid(alpha=0.3)
                    plt.tight_layout()
                    safe = col.replace('%', 'pct').replace('(', '_').replace(')', '')
                    fig.savefig(self.dir / f"history_{safe}.png", dpi=110)
                    plt.close(fig)
            log("model 1 final metrics (last snapshot):")
            last = mh.iloc[-1]
            for seg in ("all", "train", "test"):
                keys = [k for k in mh.columns if k.startswith(seg + "_")]
                if keys:
                    log("  " + seg + ": " + "  ".join(
                        f"{k.split('_', 1)[1]}={last[k]:.4f}" for k in keys
                        if isinstance(last[k], (int, float))))
        out = animate(self.frames, self.dir / "prediction_evolution",
                      fps=self.cfg.fps, make_mp4=self.cfg.mp4)
        for f in out:
            log(f"model 1 animation: {f}")
        with open(self.dir / "trained_params.pkl", "wb") as f:
            pickle.dump({"params": self.params, "best_params": self.best_params,
                         "best_loss": self.best_loss, "topology": self.topo.kind,
                         "zz_mode": self.zz_mode, "layout": self.layout}, f)

    def summary_row(self) -> dict:
        row = {"final_loss": self.loss_history[-1] if self.loss_history else np.nan,
               "best_loss": self.best_loss, "opt_level_used": self.used_opt_level}
        if self.fff:
            row.update({"fff_fights": self.fff.st.fight_count,
                        "fff_flees": self.fff.st.flee_count,
                        "fff_kappa": round(self.fff.kappa, 3),
                        "fff_final_lr": self.fff._lr,
                        "fff_noise_sigma": self.fff.noise.sigma()})
        h = np.asarray(self.loss_history, dtype=float)
        if len(h):
            k = max(1, len(h) // 5)
            row["loss_tail_mean"] = float(h[-k:].mean())
            row["loss_tail_std"] = float(h[-k:].std())
        if self.metrics_history:
            last = self.metrics_history[-1]
            for k in ("test_DA(%)", "test_MAE(Rate)", "test_IC", "test_Return(%)",
                      "all_DA(%)", "all_MAE(Rate)"):
                if k in last:
                    row[k] = last[k]
        return row

    # resume
    def state(self) -> dict:
        return {"params": self.params, "best_params": self.best_params,
                "best_loss": self.best_loss, "opt": self.opt.state(),
                "rng": self.rng.bit_generator.state,
                "loss_history": self.loss_history,
                "metrics_history": self.metrics_history,
                "fff": self.fff.state() if self.fff else None,
                "frames": [str(f) for f in self.frames]}

    def load_state(self, st: dict) -> None:
        self.params = st["params"]; self.best_params = st["best_params"]
        self.best_loss = st["best_loss"]; self.opt.load(st["opt"])
        self.rng.bit_generator.state = st["rng"]
        self.loss_history = st["loss_history"]; self.metrics_history = st["metrics_history"]
        if self.fff and st.get("fff"):
            self.fff.load_state(st["fff"])
        self.frames = [Path(f) for f in st["frames"]]


# --- 16. Model 3 (7x7 digit generation) ---

def load_digit_images(csv_path: str, d0: int, d1: int):
    df = pd.read_csv(csv_path)
    df = df[df["label"].isin([d0, d1])]
    imgs = (df.iloc[:, 1:50].to_numpy(dtype=float) > 0.5).astype(np.float32)
    lbls = (df["label"].to_numpy() == d1).astype(np.int32)
    return imgs, lbls


class CnnFilter:
    """Small classical CNN that ranks generated samples; optional (--no-cnn)."""

    _probe: tuple | None = None

    def __init__(self, seed: int):
        self.state = None
        self.seed = seed

    @classmethod
    def deps_ok(cls) -> tuple:
        """Probe the jax/flax/optax import in a child process."""
        if cls._probe is None:
            code = ("import jax, jax.numpy, optax\n"
                    "from flax import linen\n"
                    "from flax.training import train_state\n")
            try:
                r = subprocess.run([sys.executable, "-c", code],
                                   capture_output=True, timeout=300)
            except Exception as exc:  # noqa: BLE001
                cls._probe = (False, f"import probe could not run ({exc})")
                return cls._probe
            if r.returncode == 0:
                cls._probe = (True, "")
            else:
                lines = (r.stderr or b"").decode("utf-8", "replace").strip().splitlines()
                why = lines[-1] if lines else f"exit code {r.returncode}"
                if r.returncode < 0:
                    why = (f"the import CRASHED the interpreter "
                           f"(signal {-r.returncode}): {why}")
                cls._probe = (False, why)
        return cls._probe

    def fit(self, imgs: np.ndarray, lbls: np.ndarray, epochs: int) -> bool:
        ok, why = self.deps_ok()
        if not ok:
            log(f"CNN disabled ({why})")
            log("    the CNN only ranks generated samples for the cnn_* columns; "
                "NN_Cond_Acc and every raw_* metric are computed without it. "
                "Pass --no-cnn to skip this probe entirely.")
            return False
        try:
            import jax
            import jax.numpy as jnp
            import optax
            from flax import linen as nn
            from flax.training import train_state as flax_train_state
            from jax import random as jrandom
        except Exception as exc:  # noqa: BLE001
            log(f"CNN disabled ({exc.__class__.__name__}: {exc})")
            return False

        class CNN7x7(nn.Module):
            @nn.compact
            def __call__(self, x):
                x = jnp.pad(x, ((0, 0), (0, 1), (0, 1), (0, 0)))
                x = nn.relu(nn.Conv(32, (3, 3), padding="SAME")(x))
                x = nn.avg_pool(x, (2, 2), (2, 2))
                x = nn.relu(nn.Conv(64, (3, 3), padding="SAME")(x))
                x = nn.avg_pool(x, (2, 2), (2, 2))
                x = nn.relu(nn.Dense(128)(x.reshape((x.shape[0], -1))))
                return nn.Dense(1)(x)

        model = CNN7x7()
        key = jrandom.PRNGKey(self.seed)
        params = model.init(key, jnp.ones((1, 7, 7, 1)))
        st = flax_train_state.TrainState.create(apply_fn=model.apply, params=params,
                                                tx=optax.adam(1e-3))
        X = jnp.asarray(imgs.reshape(-1, 7, 7, 1))
        Y = jnp.asarray(lbls)

        @jax.jit
        def step(s, xb, yb):
            def lf(p):
                logits = s.apply_fn(p, xb).squeeze(-1)
                return optax.sigmoid_binary_cross_entropy(
                    logits, yb.astype(jnp.float32)).mean()
            loss, g = jax.value_and_grad(lf)(s.params)
            return s.apply_gradients(grads=g), loss

        for _ in tqdm(range(epochs), desc="CNN", leave=False):
            key, sk = jrandom.split(key)
            perm = jrandom.permutation(sk, len(X))
            for i in range(0, len(X), 32):
                sel = perm[i:i + 32]
                st, _ = step(st, X[sel], Y[sel])
        self.state = st
        self._jax = jax
        self._jnp = jnp
        log("CNN discriminator trained")
        return True

    def prob(self, imgs: np.ndarray) -> np.ndarray:
        if self.state is None:
            return np.full(len(imgs), 0.5)
        x = self._jnp.asarray(np.asarray(imgs).reshape(-1, 7, 7, 1))
        return np.asarray(self._jax.nn.sigmoid(
            self.state.apply_fn(self.state.params, x).squeeze(-1)))

    def select(self, imgs: np.ndarray, digit: int, n: int) -> np.ndarray:
        if self.state is None or n >= len(imgs):
            return imgs
        p = self.prob(imgs)
        score = p if digit == 1 else 1.0 - p
        return imgs[np.argsort(score)[::-1][:n]]


class Model3:
    name = "model3"

    def __init__(self, cfg: Cfg, out_dir: Path, backend, kind: str, shared=None):
        from hqrnn.config.base import Config

        cfg = resolve_cfg(cfg, 3)      # resolve "auto" options for model 3
        self.cfg = cfg
        self.dir = out_dir / "model3"
        for sub in ("frames_raw", "frames_cnn", "samples"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)

        config = Config(model=3)
        config.model_cfg.depth = cfg.depth3
        self.config = config
        mc = config.model_cfg
        self.n_D, self.n_H, self.seq_len, self.depth = mc.n_D, mc.n_H, mc.seq_len, mc.depth

        ds = config.dataset_cfg
        if shared is not None and "digits" in shared:
            self.real_imgs, self.real_lbls = shared["digits"]
        else:
            self.real_imgs, self.real_lbls = load_digit_images(
                cfg.m3_csv or ds.csv_path, ds.first_digit, ds.second_digit)
            if shared is not None:
                shared["digits"] = (self.real_imgs, self.real_lbls)
        self.real0 = self.real_imgs[self.real_lbls == 0]
        self.real1 = self.real_imgs[self.real_lbls == 1]
        log(f"model3: {len(self.real0)} images of digit {ds.first_digit}, "
            f"{len(self.real1)} of digit {ds.second_digit}")

        rng = np.random.default_rng(cfg.seed)
        i0 = rng.choice(len(self.real0), min(cfg.m3_n_real, len(self.real0)), replace=False)
        i1 = rng.choice(len(self.real1), min(cfg.m3_n_real, len(self.real1)), replace=False)
        self.R0 = self.real0[i0]
        self.R1 = self.real1[i1]
        self.target_mmd = mmd(self.R0, self.R1, cfg.mmd_sigma3)
        log(f"model3: target MMD(R0, R1) = {self.target_mmd:.6f}")

        if shared is not None and "cnn" in shared:
            self.cnn = shared["cnn"]
        else:
            self.cnn = CnnFilter(cfg.seed)
            if cfg.m3_cnn:
                self.cnn.fit(self.real_imgs, self.real_lbls, cfg.m3_cnn_epochs)
            if shared is not None:
                shared["cnn"] = self.cnn

        self.topo = make_topology(cfg.topology, self.n_D, self.n_H,
                                  cfg.line_pattern, backend)
        qc, pv = build_circuit(self.topo, self.depth, self.seq_len,
                               use_reset=False, use_encoding=False,
                               record_rows=list(range(self.seq_len)),
                               entangler=cfg.entangler, final_u3=cfg.final_u3,
                               label_gate=cfg.label_gate)
        self.logical_depth = qc.depth()
        self.tqc, self.layout, self.noise_model, self.used_opt_level = transpile_once(
            qc, backend, cfg, self.topo, kind, pv)
        self.zz_mode = resolve_zz_mode(cfg, backend)
        self.binder = Binder(self.tqc, pv, self.zz_mode)

        self.params = init_params(self.depth, self.topo.n_total, self.topo.n_edges,
                                  self.n_H, 2, rng,
                                  len(final_layer_positions(self.topo, cfg.final_u3)))
        if cfg.load_params:
            self.params = load_saved_params(cfg, "model3", self.params)
        self.rng = rng
        self.opt = NumpyAdam(lr=cfg.m3_lr, clip_norm=cfg.clip_norm,
                             weight_decay=cfg.weight_decay)
        self.fff = make_fff(cfg, cfg.m3_lr, "model3")
        # best checkpoint: centre of the lowest moving-average loss window
        self.best_params = deepcopy(self.params)
        self.best_loss = float("inf")          # best moving-average loss
        self.best_epoch = -1
        self._win = deque(maxlen=max(1, min(cfg.best_window, max(1, cfg.epochs))))
        self.best_metrics: dict = {}
        self.loss_history: list = []
        self.l0_history: list = []
        self.l1_history: list = []
        self.metrics_history: list = []
        self.frames_raw: list = []
        self.frames_cnn: list = []
        self._pending = None
        diff = paper_hw_differences(cfg, getattr(backend, "name", "") or "")
        log("model3: paper hardware configuration (Sec. IV.E, App. C): "
            + ("yes" if not diff else "no: " + "; ".join(diff)))
        log(f"model3: label gradient = "
            f"{'split (L0 to lab[0], L1 to lab[1])' if cfg.split_label_grad else 'shared total'}"
            f", {n_trainable(self.params) - self.params['lab'].size} shared parameters "
            f"vs {self.params['lab'].size} class-specific")
        log(f"model3: topology={self.topo.kind} [{self.topo.describe()}], "
            f"{self.topo.n_edges} RZZ edges in {len(self.topo.layers)} layers, "
            f"{n_trainable(self.params)} trainable parameters, "
            f"logical depth={self.logical_depth}")

    # helpers
    def _images(self, databin, index) -> np.ndarray:
        """One DataBin row as (shots, 49) binary images."""
        rows = [decode_register(databin, f"row{t}", self.n_D)[index]
                for t in range(self.seq_len)]
        return np.stack(rows, axis=1).reshape(rows[0].shape[0], -1).astype(np.float32)

    # training
    def train_pubs(self, epoch: int):
        # one job: rows (plus/0, plus/1, minus/0, minus/1) per direction
        M = self.cfg.spsa_avg
        deltas, rows, labels = [], [], []
        for _ in range(M):
            d = sample_rademacher(self.params, self.rng)
            deltas.append(d)
            pp = perturb(self.params, d, +1.0, self.cfg.m3_c)
            pm = perturb(self.params, d, -1.0, self.cfg.m3_c)
            rows += [pp, pp, pm, pm]
            labels += [0, 1, 0, 1]
        self._pending = deltas
        return [(self.tqc, self.binder.values(rows, labels), self.cfg.m3_shots)]

    def train_consume(self, epoch: int, datas: list):
        deltas = self._pending
        db, c = datas[0], self.cfg
        grads = {k: np.zeros_like(np.asarray(v, dtype=np.float64))
                 for k, v in self.params.items()}
        losses, l0s, l1s = [], [], []
        for m, delta in enumerate(deltas):
            b = 4 * m
            l_plus, l0p, l1p = gap_matching_mmd(
                self._images(db, b), self._images(db, b + 1), self.R0, self.R1,
                self.target_mmd, c.mmd_sigma3, c.mmd_lambda, c.mmd_k)
            l_minus, l0m, l1m = gap_matching_mmd(
                self._images(db, b + 2), self._images(db, b + 3), self.R0, self.R1,
                self.target_mmd, c.mmd_sigma3, c.mmd_lambda, c.mmd_k)
            losses.append(0.5 * (l_plus + l_minus))
            l0s.append(0.5 * (l0p + l0m)); l1s.append(0.5 * (l1p + l1m))
            scale = (l_plus - l_minus) / (2.0 * c.m3_c)
            for k in grads:
                if k == "lab" and c.split_label_grad:
                    # lab[c] follows its own class loss L_c
                    s0 = (l0p - l0m) / (2.0 * c.m3_c)
                    s1 = (l1p - l1m) / (2.0 * c.m3_c)
                    d_lab = np.asarray(delta[k])
                    grads[k][0] += s0 * d_lab[0] / len(deltas)
                    grads[k][1] += s1 * d_lab[1] / len(deltas)
                else:
                    grads[k] += scale * np.asarray(delta[k]) / len(deltas)
        loss = float(np.mean(losses))
        self.loss_history.append(loss)
        self.l0_history.append(float(np.mean(l0s)))
        self.l1_history.append(float(np.mean(l1s)))
        # the loss belongs to the parameters before this epoch's update
        self._win.append((loss, epoch, deepcopy(self.params)))
        if len(self._win) == self._win.maxlen:
            ma = float(np.mean([w[0] for w in self._win]))
            if ma < self.best_loss:
                _, ep, prm = self._win[len(self._win) // 2]
                self.best_loss, self.best_epoch = ma, ep
                self.best_params = deepcopy(prm)
        lr = self.fff.lr(epoch) if self.fff else None
        self.params = self.opt.update(self.params, grads, lr=lr)
        if self.fff:
            self.fff.observe(loss, epoch)
        return loss

    # snapshot
    def eval_pubs(self, epoch: int, shots: int | None = None, params=None):
        prm = self.params if params is None else params
        vals = self.binder.values([prm, prm], [0, 1])
        return [(self.tqc, vals, shots or self.cfg.m3_gen_shots)]

    def final_pubs(self, shots: int) -> list:
        """Final parameters and the best checkpoint, in one job."""
        pubs = self.eval_pubs(0, shots=shots)
        if self.best_epoch >= 0 and not self.cfg.eval_only:
            pubs += self.eval_pubs(0, shots=shots, params=self.best_params)
        return pubs

    def final_consume(self, epoch: int, datas: list) -> None:
        self.eval_consume(epoch, datas[:1], final=True)
        if len(datas) > 1:
            self.best_consume(datas[1])

    def best_consume(self, db) -> dict:
        gen0, gen1 = self._images(db, 0), self._images(db, 1)
        np.save(self.dir / "samples" / "best_gen0.npy", gen0.astype(np.int8))
        np.save(self.dir / "samples" / "best_gen1.npy", gen1.astype(np.int8))
        n_sel = self.cfg.m3_select or max(1, int(0.4 * len(gen0)))
        sel0, sel1 = self.cnn.select(gen0, 0, n_sel), self.cnn.select(gen1, 1, n_sel)
        row = {"epoch": self.best_epoch, "ma_loss": self.best_loss,
               "window": self._win.maxlen}
        row.update(self.score(sel0, sel1, prefix="cnn_"))
        row.update(self.score(gen0, gen1, prefix="raw_"))
        row["NN_Cond_Acc"] = metric_nn_class_acc(
            self.real_imgs, self.real_lbls, gen0, gen1,
            rng=np.random.default_rng(self.cfg.seed))
        self.best_metrics = row
        (self.dir / "best_checkpoint_metrics.json").write_text(
            json.dumps(row, indent=2, default=float))
        self.plot_final(gen0, gen1, sel0, sel1, self.best_epoch,
                        fname="results_best.png",
                        what=f"best checkpoint (moving-average window "
                             f"{self._win.maxlen})")
        log("model 3 best checkpoint (epoch %d, MA loss %.5f): NN_Cond_Acc %.1f, "
            "raw_BFD %.4f" % (self.best_epoch, self.best_loss, row["NN_Cond_Acc"],
                              row.get("raw_BFD", float("nan"))))
        return row

    def eval_consume(self, epoch: int, datas: list, final: bool = False):
        db = datas[0]
        gen0, gen1 = self._images(db, 0), self._images(db, 1)
        np.save(self.dir / "samples" / f"gen0_epoch_{epoch:04d}.npy", gen0.astype(np.int8))
        np.save(self.dir / "samples" / f"gen1_epoch_{epoch:04d}.npy", gen1.astype(np.int8))

        n_sel = self.cfg.m3_select or max(1, int(0.4 * len(gen0)))
        sel0 = self.cnn.select(gen0, 0, n_sel)
        sel1 = self.cnn.select(gen1, 1, n_sel)
        loss = self.loss_history[-1] if self.loss_history else float("nan")

        f_raw = self.dir / "frames_raw" / f"epoch_{epoch:04d}.png"
        save_frame_pair(kde_stack(gen0), kde_stack(gen1), epoch, loss, f_raw,
                        subtitle=f"raw samples ({len(gen0)} shots per digit)")
        self.frames_raw.append(f_raw)

        f_cnn = self.dir / "frames_cnn" / f"epoch_{epoch:04d}.png"
        save_frame_pair(kde_stack(sel0), kde_stack(sel1), epoch, loss, f_cnn,
                        subtitle=f"CNN-filtered top {n_sel} per digit")
        self.frames_cnn.append(f_cnn)

        row = {"epoch": epoch, "loss": loss}
        row.update(self.score(sel0, sel1, prefix="cnn_"))
        row.update(self.score(gen0, gen1, prefix="raw_"))
        # conditioning metric with no classifier or selection step
        row["NN_Cond_Acc"] = metric_nn_class_acc(
            self.real_imgs, self.real_lbls, gen0, gen1,
            rng=np.random.default_rng(self.cfg.seed))
        self.metrics_history.append(row)
        if final:
            self.plot_final(gen0, gen1, sel0, sel1, epoch)
        return row

    def score(self, s0: np.ndarray, s1: np.ndarray, prefix: str = "") -> dict:
        return score_samples(self.real_imgs, self.cnn, s0, s1, prefix, self.cfg.seed)

    def plot_final(self, gen0, gen1, sel0, sel1, epoch: int,
                   fname: str = "results.png", what: str = "") -> None:
        fig = plt.figure(figsize=(16, 11))
        fig.suptitle(f"HQRNN model 3 - {what + ', ' if what else ''}epoch {epoch} "
                     f"[topology={self.topo.kind}, depth={self.depth}]",
                     fontsize=13, fontweight="bold")
        for col, (imgs, d) in enumerate(((sel0, 0), (sel1, 1))):
            ax = fig.add_subplot(3, 2, 1 + col)
            ax.imshow(kde_stack(imgs), cmap="Greys_r"); ax.axis("off")
            ax.set_title(f"KDE density - digit {d} (CNN filtered)")
        for r, (pair, label) in enumerate((((sel0, sel1), "CNN filtered"),
                                           ((gen0, gen1), "Raw samples"))):
            for col, imgs in enumerate(pair):
                ax = fig.add_subplot(3, 2, 3 + 2 * r + col)
                ax.axis("off")
                ax.set_title(f"{label} - digit {col}")
                n_show = min(8, len(imgs))
                for k in range(n_show):
                    sub = ax.inset_axes([k / n_show, 0, 1 / n_show, 1])
                    sub.imshow(imgs[k].reshape(7, 7), cmap="binary", vmin=0, vmax=1)
                    sub.axis("off")
        plt.tight_layout()
        fig.savefig(self.dir / fname, dpi=130, bbox_inches="tight")
        plt.close(fig)

    # finalisation
    def finalize(self) -> None:
        if self.fff:
            self.fff.finalize(self.dir)
        if self.loss_history:
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.plot(self.loss_history, lw=1.0, color="steelblue")
            if self.l0_history:
                ax.plot(self.l0_history, lw=0.9, color="#2e7d32", alpha=0.8,
                        label="L0  (digit 0 term)")
                ax.plot(self.l1_history, lw=0.9, color="#c62828", alpha=0.8,
                        label="L1  (digit 1 term)")
                ax.legend(fontsize=8)
            ax.set_xlabel("SPSA epoch"); ax.set_ylabel("Gap-Matching MMD")
            ax.set_title("Model 3 SPSA loss"); ax.grid(alpha=0.3)
            plt.tight_layout()
            fig.savefig(self.dir / "spsa_loss_curve.png", dpi=120)
            plt.close(fig)
            cols = {"epoch": np.arange(len(self.loss_history)), "loss": self.loss_history}
            if self.l0_history:
                cols["L0"] = self.l0_history
                cols["L1"] = self.l1_history
            pd.DataFrame(cols).to_csv(self.dir / "loss_history.csv", index=False)
        if self.metrics_history:
            mh = pd.DataFrame(self.metrics_history)
            mh.to_csv(self.dir / "metrics_history.csv", index=False)
            log("model 3 final metrics (last snapshot):")
            last = mh.iloc[-1]
            log("  " + "  ".join(f"{k}={last[k]:.4f}" for k in mh.columns
                                 if k != "epoch" and isinstance(last[k], (int, float))))
        for frames, base in ((self.frames_raw, self.dir / "kde_evolution_raw"),
                             (self.frames_cnn, self.dir / "kde_evolution_cnn")):
            for f in animate(frames, base, fps=self.cfg.fps, make_mp4=self.cfg.mp4):
                log(f"model 3 animation: {f}")
        with open(self.dir / "trained_params.pkl", "wb") as f:
            pickle.dump({"params": self.params, "best_params": self.best_params,
                         "best_loss": self.best_loss, "best_epoch": self.best_epoch,
                         "best_window": self._win.maxlen, "topology": self.topo.kind,
                         "zz_mode": self.zz_mode, "layout": self.layout}, f)

    def summary_row(self) -> dict:
        row = {"final_loss": self.loss_history[-1] if self.loss_history else np.nan,
               "best_loss": self.best_loss, "best_epoch": self.best_epoch,
               "opt_level_used": self.used_opt_level,
               "esp": ((self.tqc.metadata or {}).get("esp") or {}).get("esp", np.nan)}
        if self.fff:
            row.update({"fff_fights": self.fff.st.fight_count,
                        "fff_flees": self.fff.st.flee_count,
                        "fff_kappa": round(self.fff.kappa, 3),
                        "fff_final_lr": self.fff._lr,
                        "fff_noise_sigma": self.fff.noise.sigma()})
        h = np.asarray(self.loss_history, dtype=float)
        if len(h):
            k = max(1, len(h) // 5)
            row["loss_tail_mean"] = float(h[-k:].mean())
            row["loss_tail_std"] = float(h[-k:].std())
        if self.metrics_history:
            # raw_ and cnn_ metrics; cnn_CNN_Acc is circular
            for k, v in self.metrics_history[-1].items():
                if k.startswith(("raw_", "cnn_")) or k == "NN_Cond_Acc":
                    row[k] = v
        for k, v in self.best_metrics.items():
            if k.startswith(("raw_", "cnn_")) or k == "NN_Cond_Acc":
                row[f"best_{k}"] = v
        return row

    def state(self) -> dict:
        return {"params": self.params, "best_params": self.best_params,
                "best_loss": self.best_loss, "opt": self.opt.state(),
                "rng": self.rng.bit_generator.state,
                "loss_history": self.loss_history,
                "l0_history": self.l0_history, "l1_history": self.l1_history,
                "metrics_history": self.metrics_history,
                "frames_raw": [str(f) for f in self.frames_raw],
                "fff": self.fff.state() if self.fff else None,
                "best_epoch": self.best_epoch, "best_win": list(self._win),
                "frames_cnn": [str(f) for f in self.frames_cnn]}

    def load_state(self, st: dict) -> None:
        self.params = st["params"]; self.best_params = st["best_params"]
        self.best_loss = st["best_loss"]; self.opt.load(st["opt"])
        self.rng.bit_generator.state = st["rng"]
        self.loss_history = st["loss_history"]; self.metrics_history = st["metrics_history"]
        self.l0_history = st.get("l0_history", []); self.l1_history = st.get("l1_history", [])
        self.frames_raw = [Path(f) for f in st["frames_raw"]]
        if self.fff and st.get("fff"):
            self.fff.load_state(st["fff"])
        self.frames_cnn = [Path(f) for f in st["frames_cnn"]]
        self.best_epoch = int(st.get("best_epoch", -1))
        self._win.extend(st.get("best_win", []))


# --- 17. Orchestration ---

# topology sweep: only the entangling edges change between arms
ABLATION_ARMS = [
    ("00_hw_line", "path, D H D H -- zero SWAPs, 2 brickwork layers", {}),
    ("01_cross_only", "D_i-H_i matching only: half the 2q gates, but the "
                      "register factorises into 7 independent pairs",
     {"topology": "cross_only"}),
    ("02_hw_cycle", "periodic boundary: 14-cycle on a square lattice, "
                    "12-cycle + 2 pendants on heavy-hex",
     {"topology": "hw_cycle"}),
    ("03_hw_star", "low-diameter tree (max degree 3): same 13 edges, "
                   "diameter 6 instead of 13",
     {"topology": "hw_star"}),
]


def select_arms(spec: str) -> list:
    """Arms whose name starts with one of the prefixes; the baseline is always kept."""
    want = tuple(w.strip() for w in spec.split(",") if w.strip())
    if not want:
        return list(ABLATION_ARMS)
    return [a for a in ABLATION_ARMS
            if a[0].startswith("00_") or a[0].startswith(want)]


# measured QPU s per job on ibm_fez at 1024 shots, without / with twirling
JOB_S_PLAIN, JOB_S_TWIRL = 1.77, 2.74


class QpuCost:
    """QPU seconds of one job, a + b * shots, refit from the run's job log."""

    def __init__(self, cfg: Cfg, backend=None, duration_s=None):
        self.a0 = cfg.qpu_job_s or (JOB_S_TWIRL if cfg.twirling else JOB_S_PLAIN)
        self.rep = chosen_rep_delay(cfg, backend) if backend is not None else 2.5e-4
        self.dur = (float(duration_s) if duration_s and duration_s == duration_s
                    else 2.0e-5)
        self.b0 = cfg.qpu_shot_s or (self.rep + self.dur)
        self.a, self.b, self.source = self.a0, self.b0, "prior"

    def describe(self) -> str:
        return (f"{self.a:.2f} s/job + {self.b * 1e3:.3f} ms/shot "
                f"[rep delay {self.rep * 1e6:.0f} us + circuit {self.dur * 1e6:.1f} us; "
                f"{self.source}]")

    def refit(self, job_log: list) -> None:
        rows = [(float(r["shots"]), float(r["qpu_s"])) for r in job_log[-600:]
                if r.get("qpu_s") is not None and not r.get("qpu_estimated")
                and r["qpu_s"] == r["qpu_s"]]
        if len(rows) < 3:
            return
        x, y = np.asarray(rows).T
        if len(np.unique(np.round(x, -1))) >= 2 and np.ptp(x) > 0.2 * x.mean():
            A = np.vstack([np.ones_like(x), x]).T
            (fa, fb), *_ = np.linalg.lstsq(A, y, rcond=None)
            if fa >= 0 and fb > 0:
                self.a, self.b = float(fa), float(fb)
                self.source = f"fit on {len(rows)} jobs"
                return
        r = float(y.mean() / (self.a0 + self.b0 * x.mean()))
        self.a, self.b = self.a0 * r, self.b0 * r
        self.source = f"prior x {r:.2f} from {len(rows)} jobs"

    def __call__(self, shots: float) -> float:
        return self.a + self.b * float(shots)


def circuit_duration(models: list) -> float:
    ds = [((m.tqc.metadata or {}).get("esp") or {}).get("duration_s") for m in models]
    ds = [d for d in ds if d and d == d]
    return max(ds) if ds else float("nan")


def estimate(cfg: Cfg, models: list, backend=None) -> dict:
    n_evals = cfg.epochs // cfg.eval_every
    detail = {}
    per_train = per_eval = final = 0
    for m in models:
        if isinstance(m, Model1):
            tr = 2 * m.cfg.spsa_avg * min(cfg.m1_batch, len(m.X_train)) * cfg.m1_shots
            ev = len(m.X_all) * cfg.m1_pred_shots
            detail["model1_train_shots"] = cfg.epochs * tr
            detail["model1_eval_shots"] = n_evals * ev
        else:
            tr = 4 * m.cfg.spsa_avg * cfg.m3_shots     # 4K parameter sets x shots
            ev = 2 * cfg.m3_gen_shots
            fin = 2 * cfg.m3_final_gen * (1 if cfg.eval_only else 2)   # + best ckpt
            detail["model3_train_shots"] = cfg.epochs * tr
            detail["model3_gen_shots"] = n_evals * ev + fin
            final += fin
        per_train += tr
        per_eval += ev
    shots = cfg.epochs * per_train + n_evals * per_eval + final
    jobs = cfg.epochs + n_evals * len(models) + (1 if final else 0)
    cost = QpuCost(cfg, backend, circuit_duration(models))
    qpu = (cfg.epochs * cost(per_train) + n_evals * len(models) * cost.a
           + n_evals * cost.b * per_eval + (cost(final) if final else 0.0))
    detail.update({
        "total_shots": shots, "jobs": jobs, "snapshots": n_evals,
        "shots_per_train_job": per_train, "shots_per_snapshot": per_eval,
        "final_shots": final,
        "qpu_minutes": round(qpu / 60.0, 1),
        "qpu_cost_model": cost.describe(),
    })
    if cfg.qpu_budget_min > 0:
        per_epoch = cost(per_train) + (len(models) * cost.a + cost.b * per_eval) / cfg.eval_every
        room = cfg.qpu_budget_min * 60.0 - (cost(final) if final else 0.0)
        detail["epochs_in_budget"] = int(max(0.0, room) // per_epoch)
    return detail


def confirm(cfg: Cfg, est: dict, kind: str) -> bool:
    target = ("IBM QPU" if kind == "hardware"
              else ("Aer + device noise" if cfg.noisy else "Aer (noiseless)"))
    print("\n" + "=" * 74)
    print(f"  Execution target : {target}   mode={cfg.exec_mode}")
    print(f"  Epochs           : {cfg.epochs} (snapshot every {cfg.eval_every})")
    for k, v in est.items():
        print(f"  {k:<18}: {v:,}" if isinstance(v, int) else f"  {k:<18}: {v}")
    if kind == "hardware" and cfg.exec_mode == "session":
        print("  WARNING: session mode bills wall-clock time, including the classical")
        print("           gaps between jobs. Use --mode batch for per-job billing.")
    print("=" * 74)
    if cfg.yes or kind != "hardware":
        return True
    try:
        return input("proceed? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def load_saved_params(cfg: Cfg, model_name: str, current: dict) -> dict:
    """Parameters from a previous run's trained_params.pkl, shape-checked."""
    p = Path(cfg.load_params)
    if p.is_dir():
        cand = [p / model_name / "trained_params.pkl", p / "trained_params.pkl"]
        p = next((c for c in cand if c.exists()), cand[0])
    if not p.exists():
        raise SystemExit(f"--load-params: {p} not found")
    with open(p, "rb") as f:
        blob = pickle.load(f)
    key = "best_params" if cfg.use_best else "params"
    saved = blob.get(key) or blob.get("params")
    bad = [k for k in current
           if k not in saved or np.asarray(saved[k]).shape != np.asarray(current[k]).shape]
    if bad or set(saved) - set(current):
        raise SystemExit(
            f"--load-params: {p} does not match this ansatz "
            f"(mismatched: {bad or sorted(set(saved) - set(current))}). "
            f"It was saved with topology={blob.get('topology')}; check --depth3, "
            f"--final-1q and --topology.")
    log(f"loaded {key} from {p} (saved best_loss {blob.get('best_loss', float('nan')):.6f})")
    return {k: np.asarray(v, dtype=np.float64).copy() for k, v in saved.items()}


def build_models(cfg: Cfg, out: Path, backend, kind: str, shared=None) -> list:
    want = [1, 3] if cfg.only == 0 else [cfg.only]
    models: list = []
    if 1 in want:
        models.append(Model1(cfg, out, backend, kind, shared))
    if 3 in want:
        models.append(Model3(cfg, out, backend, kind, shared))
    return models


def run_once(cfg: Cfg, out: Path, backend, kind: str, shared=None,
             quiet: bool = False) -> dict:
    """Train and evaluate every requested model for cfg.epochs, then finalise."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str))

    models = build_models(cfg, out, backend, kind, shared)
    for m in models:   # each model's cfg with every "auto" option resolved
        (m.dir / "config_resolved.json").write_text(
            json.dumps(asdict(m.cfg), indent=2, default=str))
    est = estimate(cfg, models, backend if kind == "hardware" else None)
    if not quiet and not confirm(cfg, est, kind):
        log("aborted before submitting anything")
        return {}

    state_path = out / "state.pkl"
    start_epoch = 0
    st = None
    if cfg.resume and state_path.exists():
        with open(state_path, "rb") as f:
            st = pickle.load(f)
        start_epoch = int(st["epoch"]) + 1
        for m in models:
            if m.name in st:
                m.load_state(st[m.name])
        log(f"resumed at epoch {start_epoch}")

    if kind == "hardware" and cfg.twirling:
        try:
            if any("rzz" in m.tqc.count_ops() for m in models):
                log("native fractional RZZ is in the circuit; gate twirling is not "
                    "supported with it, so only measurement twirling is enabled")
        except Exception:
            pass

    # hardware: one job for all models; simulator: one run per model
    one_job = kind == "hardware"
    checked = False
    snap_fail: dict = {}
    start_level = 0
    if kind == "hardware" and cfg.twirling:
        try:
            if any("rzz" in m.tqc.count_ops() for m in models):
                start_level = 1
        except Exception:
            pass
    t_start = time.time()
    cost = QpuCost(cfg, backend if kind == "hardware" else None, circuit_duration(models))
    budget_s = (cfg.qpu_budget_min * 60.0
                if kind == "hardware" and cfg.qpu_budget_min > 0 else 0.0)
    tr_shots = est.get("shots_per_train_job", 0)
    ev_shots = est.get("shots_per_snapshot", 0)
    fin_shots = est.get("final_shots", 0)

    def per_epoch_s() -> float:
        return cost(tr_shots) + (len(models) * cost.a + cost.b * ev_shots) / cfg.eval_every

    def reserve_s() -> float:
        return cost(fin_shots) if fin_shots else 0.0

    with Runner(cfg, backend, kind, cfg.exec_mode) as runner:
        runner.supp_level = start_level
        if st is not None and st.get("runner"):
            runner.load_state(st["runner"])
            log(f"QPU tally carried over: {runner.qpu_seconds / 60:.1f} min in "
                f"{runner.jobs} jobs")
        if kind == "hardware":
            runner.cost_model = cost
            cost.refit(runner.job_log)
            left = max(0, cfg.epochs - start_epoch)
            need = left * per_epoch_s() + reserve_s()
            msg = (f"QPU plan: {per_epoch_s():.2f} s/epoch ({cost.describe()}); "
                   f"{left} epochs + final generation ~ {need / 60:.0f} min")
            if budget_s:
                room = budget_s - runner.qpu_seconds - reserve_s()
                reach = start_epoch + int(max(0.0, room) // per_epoch_s())
                msg += (f"; budget {cfg.qpu_budget_min:g} min -> "
                        + ("all of them fit" if reach >= cfg.epochs
                           else f"training stops near epoch {reach}"))
            log(msg)

        def save_state(ep: int) -> None:
            with open(state_path, "wb") as f:
                pickle.dump({"epoch": ep, "runner": runner.state(),
                             **{m.name: m.state() for m in models}}, f)

        fails, last_ok, stop_reason = 0, start_epoch - 1, ""
        epochs = 0 if cfg.eval_only else cfg.epochs
        if cfg.eval_only:
            log("--eval-only: no training, generating with the loaded parameters")
        pbar = tqdm(range(start_epoch, epochs), desc=out.name, initial=start_epoch,
                    total=epochs)
        for epoch in pbar:
            if budget_s:
                if epoch % 10 == 0:
                    cost.refit(runner.job_log)
                if runner.qpu_seconds + per_epoch_s() + reserve_s() > budget_s:
                    log(f"QPU budget: {runner.qpu_seconds / 60:.1f} of "
                        f"{cfg.qpu_budget_min:g} min used; one more epoch "
                        f"(~{per_epoch_s():.1f} s) plus the final generation "
                        f"(~{reserve_s():.0f} s) would pass it. Training stops at "
                        f"epoch {epoch}.")
                    stop_reason = "qpu_budget"
                    break
            losses = {}
            try:
                if one_job:
                    pubs, spans = [], []
                    for m in models:
                        p = m.train_pubs(epoch)
                        spans.append((len(pubs), len(p)))
                        pubs.extend(p)
                    datas = runner.run(pubs, tag=f"train_e{epoch}")
                    if not checked:
                        m0 = models[0]
                        reg = m0.pred_reg if isinstance(m0, Model1) else "row0"
                        selfcheck_decoder(datas[0], reg, m0.n_D)
                        checked = True
                    for m, (off, n) in zip(models, spans):
                        losses[m.name] = m.train_consume(epoch, datas[off:off + n])
                else:
                    for m in models:
                        d = runner.run(m.train_pubs(epoch), tag=f"train_{m.name}_e{epoch}",
                                       noise_model=m.noise_model)
                        if not checked:
                            reg = m.pred_reg if isinstance(m, Model1) else "row0"
                            selfcheck_decoder(d[0], reg, m.n_D)
                            checked = True
                        losses[m.name] = m.train_consume(epoch, d)
            except Exception as exc:  # noqa: BLE001
                fails += 1
                log(f"epoch {epoch}: skipped ({exc})")
                if fails >= cfg.max_consecutive_fail:
                    # service or batch down: save state and let the caller resume
                    save_state(last_ok)
                    raise RuntimeError(
                        f"{fails} consecutive epochs failed (last: {exc}); state "
                        f"saved at epoch {last_ok}, rerun with --resume") from exc
                continue
            fails, last_ok = 0, epoch
            if kind == "hardware":
                save_state(epoch)          # the QPU tally must survive a crash

            if (epoch + 1) % cfg.eval_every == 0:
                for m in models:
                    try:
                        spr = 1 if isinstance(m, Model1) else None
                        d = runner.run(m.eval_pubs(epoch + 1),
                                       tag=f"eval_{m.name}_e{epoch + 1}",
                                       shots_per_randomization=spr,
                                       noise_model=None if one_job else m.noise_model)
                        m.eval_consume(epoch + 1, d)
                    except Exception as exc:  # noqa: BLE001
                        # report a repeated snapshot failure once, then every 50th time
                        key = (m.name, f"{exc.__class__.__name__}: {exc}")
                        snap_fail[key] = snap_fail.get(key, 0) + 1
                        n_fail = snap_fail[key]
                        if n_fail == 1:
                            log(f"epoch {epoch + 1}: {m.name} SNAPSHOT FAILED: "
                                f"{key[1]}")
                            log(f"    metrics_history.csv will be empty while this "
                                f"persists; samples/*.npy are still written, so "
                                f"`--rescore --out {out}` can rebuild the table "
                                f"afterwards without re-running anything")
                        elif n_fail % 50 == 0:
                            log(f"epoch {epoch + 1}: {m.name} snapshot still failing "
                                f"({n_fail}x): {key[1]}")
                save_state(epoch)
                pd.DataFrame(runner.job_log).to_csv(out / "job_log.csv", index=False)
                if budget_s and (epoch + 1) % (cfg.eval_every * 10) == 0:
                    room = budget_s - runner.qpu_seconds - reserve_s()
                    reach = epoch + 1 + int(max(0.0, room) // per_epoch_s())
                    log(f"QPU {runner.qpu_seconds / 60:.1f} of "
                        f"{cfg.qpu_budget_min:g} min at epoch {epoch + 1}; "
                        f"{per_epoch_s():.2f} s/epoch ({cost.source}), "
                        + (f"all {cfg.epochs} epochs fit" if reach >= cfg.epochs
                           else f"the budget ends training near epoch {reach}"))

            post = {**{k: f"{v:.5f}" for k, v in losses.items()},
                    "qpu_s": f"{runner.qpu_seconds:.1f}", "jobs": runner.jobs}
            fffs = [m.fff for m in models if getattr(m, "fff", None) is not None]
            if fffs:
                post["mode"] = "/".join(f.st.mode[:2] for f in fffs)
                post["lr"] = "/".join(f"{f._lr:.2g}" for f in fffs)
            pbar.set_postfix(post)
            if fffs and all(f.finished for f in fffs):
                log(f"FFF: every model hit its stop condition at epoch {epoch}; "
                    f"finishing early")
                stop_reason = "fff_stop"
                break
        done_epochs = last_ok + 1

        # final, higher-statistics generation for model 3
        for m in models:
            if isinstance(m, Model1) and cfg.eval_only:
                try:
                    d = runner.run(m.eval_pubs(0), tag="eval_only",
                                   shots_per_randomization=1,
                                   noise_model=None if one_job else m.noise_model)
                    m.eval_consume(0, d)
                except Exception as exc:  # noqa: BLE001
                    log(f"eval-only generation failed ({exc})")
            if isinstance(m, Model3):
                try:
                    # final parameters and the best checkpoint ride in one job
                    d = runner.run(m.final_pubs(cfg.m3_final_gen), tag="final_gen",
                                   noise_model=None if one_job else m.noise_model)
                    m.final_consume(done_epochs, d)
                except Exception as exc:  # noqa: BLE001
                    log(f"final generation failed ({exc})")

        summary = runner.summary()
        pd.DataFrame(runner.job_log).to_csv(out / "job_log.csv", index=False)

    for m in models:
        m.finalize()

    summary["wall_seconds"] = round(time.time() - t_start, 1)
    summary["estimate"] = est
    summary["epochs_done"] = done_epochs
    summary["stopped"] = stop_reason or "completed"
    if kind == "hardware":
        summary["qpu_cost_model"] = {"job_s": cost.a, "shot_s": cost.b,
                                     "rep_delay_s": cost.rep, "source": cost.source}
    for m in models:
        summary[m.name] = m.summary_row()
        summary[f"{m.name}_2q_gates"] = int(sum(
            m.tqc.count_ops().get(g, 0) for g in ("cz", "ecr", "cx", "rzz")))
        summary[f"{m.name}_depth"] = int(m.tqc.depth())
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def rescore_model3(cfg: Cfg, out: Path) -> None:
    """Rebuild model 3's metrics table from the samples a finished run left behind."""
    from hqrnn.config.base import Config

    d = out / "model3"
    sdir = d / "samples"
    files = sorted(sdir.glob("gen0_epoch_*.npy"))
    if not files:
        raise SystemExit(f"no gen0_epoch_*.npy under {sdir}")
    log(f"rescore: {len(files)} snapshots in {sdir}")

    config = Config(model=3)
    ds = config.dataset_cfg
    real, lbl = load_digit_images(cfg.m3_csv or ds.csv_path, ds.first_digit,
                                  ds.second_digit)
    cnn = CnnFilter(cfg.seed)
    if cfg.m3_cnn:
        cnn.fit(real, lbl, cfg.m3_cnn_epochs)

    hist = None
    lf = d / "loss_history.csv"
    if lf.exists():
        hist = pd.read_csv(lf)
        log(f"rescore: joining losses from {lf.name} ({len(hist)} epochs)")

    rows = []
    for p0 in tqdm(files, desc="rescore"):
        ep = int(p0.stem.rsplit("_", 1)[-1])
        p1 = sdir / f"gen1_epoch_{ep:04d}.npy"
        if not p1.exists():
            continue
        gen0 = np.load(p0).astype(np.float32)
        gen1 = np.load(p1).astype(np.float32)
        n_sel = cfg.m3_select or max(1, int(0.4 * len(gen0)))
        sel0, sel1 = cnn.select(gen0, 0, n_sel), cnn.select(gen1, 1, n_sel)
        # the snapshot at epoch e reports the loss of SPSA epoch e-1
        loss = float("nan")
        if hist is not None and 0 <= ep - 1 < len(hist):
            loss = float(hist["loss"].iloc[ep - 1])
        row = {"epoch": ep, "loss": loss}
        row.update(score_samples(real, cnn, sel0, sel1, "cnn_", cfg.seed))
        row.update(score_samples(real, cnn, gen0, gen1, "raw_", cfg.seed))
        row["NN_Cond_Acc"] = metric_nn_class_acc(
            real, lbl, gen0, gen1, rng=np.random.default_rng(cfg.seed))
        rows.append(row)

    mh = pd.DataFrame(rows).sort_values("epoch").reset_index(drop=True)
    csv = d / "metrics_history.csv"
    mh.to_csv(csv, index=False)
    log(f"rescore: wrote {csv} ({len(mh)} rows)")

    panels = [("NN_Cond_Acc", "conditioning, nearest-neighbour (%)", 50.0),
              ("raw_CNN_Acc", "conditioning, CNN on all samples (%)", 50.0),
              ("raw_BFD", "BFD [raw] (lower is better)", None),
              ("loss", "Gap-Matching MMD", 0.2447)]
    panels = [p for p in panels if p[0] in mh and mh[p[0]].notna().any()]
    if panels:
        fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.5 * len(panels)),
                                 sharex=True, squeeze=False)
        for ax, (col, label, ref) in zip(axes[:, 0], panels):
            ax.plot(mh["epoch"], mh[col], "o-", ms=2.5, lw=1.0, color="#1565c0")
            if ref is not None:
                ax.axhline(ref, color="0.4", ls="--", lw=1.0,
                           label=("chance" if ref == 50.0 else
                                  "no-conditioning floor"))
                ax.legend(fontsize=8)
            ax.set_ylabel(label, fontsize=8)
            ax.grid(alpha=0.3)
        axes[-1, 0].set_xlabel("epoch")
        fig.suptitle(f"model 3 metrics rebuilt from samples: {out.name}",
                     fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        png = d / "metrics_history.png"
        fig.savefig(png, dpi=125, bbox_inches="tight")
        plt.close(fig)
        log(f"rescore: wrote {png}")

    last = mh.iloc[-1]
    print("\n" + "=" * 74)
    print(f"  RESCORED model 3, last snapshot (epoch {int(last['epoch'])})")
    print("=" * 74)
    for k in mh.columns:
        if k != "epoch" and isinstance(last[k], (int, float)):
            print(f"  {k:<32}: {last[k]:.4f}")
    print("=" * 74)


def print_summary(summary: dict, out: Path, kind: str) -> None:
    print("\n" + "=" * 74)
    print("  RUN SUMMARY")
    print("=" * 74)
    print(f"  jobs submitted      : {summary.get('jobs')}")
    print(f"  PUBs                : {summary.get('pubs')}")
    print(f"  shots               : {summary.get('shots', 0):,}")
    print(f"  billed QPU seconds  : "
          f"{summary.get('qpu_seconds') if kind == 'hardware' else 'n/a (simulator)'}")
    print(f"  wall clock seconds  : {summary.get('wall_seconds')}")
    print(f"  outputs             : {out.resolve()}")
    print("=" * 74)


def ablation_row(summary: dict) -> dict:
    row = {"status": "ok", "wall_s": summary.get("wall_seconds"),
           "qpu_s": summary.get("qpu_seconds"),
           "epochs_done": summary.get("epochs_done"), "stopped": summary.get("stopped")}
    for mname in ("model1", "model3"):
        if mname in summary:
            row[f"{mname}_depth"] = summary.get(f"{mname}_depth")
            row[f"{mname}_2q"] = summary.get(f"{mname}_2q_gates")
            for k, v in summary[mname].items():
                row[f"{mname}_{k}"] = v
    return row


def run_ablation(cfg: Cfg, root: Path) -> None:
    """Run every arm of the sweep back to back and write one comparison table."""
    if cfg.noisy and not (cfg.fake or cfg.calibrate_from):
        raise SystemExit("--noisy needs --fake ibm_fez or --calibrate-from <backend>")
    if cfg.noisy and not cfg.emulate:
        log("NOTE: --dd and --no-twirling are Runtime options and do nothing in a "
            "local run. Use --emulate to schedule the circuit and pad the idle "
            "windows locally so idle decoherence is actually simulated.")

    arms = select_arms(cfg.arms)
    log(f"ablation: {len(arms)} arms: {', '.join(a[0] for a in arms)}")
    if cfg.eval_only:
        log("ablation in --eval-only mode: each arm loads its own trained "
            "parameters and is only generated and scored, not retrained")

    shared: dict = {}          # data handler, digit images and CNN reused across arms
    rows: list = []
    t0 = time.time()
    for i, (name, note, overrides) in enumerate(arms):
        arm_out = root / name
        log("=" * 70)
        log(f"ARM {i}/{len(arms) - 1}  {name}  ({note})")
        if rows:
            done = time.time() - t0
            left = done / len(rows) * (len(arms) - len(rows))
            log(f"elapsed {done / 60:.1f} min, roughly {left / 60:.1f} min left")
        log("=" * 70)

        arm_cfg = replace(cfg, ablation=False, out=str(arm_out), yes=True, **overrides)
        if cfg.load_params:
            # each arm loads its own trained parameters, else the baseline's
            root_lp = Path(cfg.load_params)
            for cand in (root_lp / name, root_lp / "00_base", root_lp):
                if (cand / "model3" / "trained_params.pkl").exists() or \
                   (cand / "model1" / "trained_params.pkl").exists():
                    arm_cfg = replace(arm_cfg, load_params=str(cand))
                    break
        row = {"arm": name, "note": note,
               "changed": ", ".join(f"{k}={v}" for k, v in overrides.items()) or "-"}
        try:
            backend, kind = open_backend(arm_cfg, min_qubits=14)
            summary = run_once(arm_cfg, arm_out, backend, kind, shared, quiet=True)
            row.update(ablation_row(summary))
        except Exception as exc:  # noqa: BLE001
            row["status"] = f"skipped: {exc}"
            log(f"ARM {name} skipped: {exc}")
        rows.append(row)
        ddf = compare_ablation(root, rows)
        log(f"comparison updated: ablation_summary.csv, ablation_deltas.csv, "
            f"ablation_metrics.png, ablation_cost.png, ablation_loss_curves.png "
            f"({len(rows)} arms)")

    print_ablation_table(pd.DataFrame(rows), ddf)
    print(f"total {(time.time() - t0) / 60:.1f} min, output in {root.resolve()}")


# --- 18. Ablation comparison ---

# direction: +1 when higher is better, -1 when lower is better
_GEN_METRICS = [("BFD", -1), ("Uniqueness", +1), ("Novelty", +1),
                ("Recall", +1), ("HMean", +1)]

COMPARE_METRICS = (
    # conditioning first, chance is 50%
    [("model3_best_NN_Cond_Acc", "best ckpt: conditioning, nearest-neighbour (%)", +1, None),
     ("model3_best_raw_CNN_Acc", "best ckpt: conditioning, CNN on all samples (%)", +1, None),
     ("model3_best_raw_BFD", "best ckpt: BFD [raw]", -1, None),
     ("model3_best_raw_HMean", "best ckpt: HMean [raw]", +1, None),
     ("model3_NN_Cond_Acc", "model 3 conditioning, nearest-neighbour (%)", +1, None),
     ("model3_raw_CNN_Acc", "model 3 conditioning, CNN on all samples (%)", +1, None),
     ("model3_loss_tail_mean", "model 3 loss (tail mean)", -1, "model3_loss_tail_std"),
     ("model3_best_loss", "model 3 best loss", -1, None)]
    + [(f"model3_raw_{n}", f"model 3 {n} [raw]", d, None) for n, d in _GEN_METRICS]
    + [(f"model3_cnn_{n}", f"model 3 {n} [CNN filtered]", d, None) for n, d in _GEN_METRICS]
    + [("model1_loss_tail_mean", "model 1 MMD loss", -1, "model1_loss_tail_std"),
       ("model1_test_DA(%)", "model 1 test DA (%)", +1, None),
       ("model1_test_MAE(Rate)", "model 1 test MAE of rate", -1, None),
       ("model1_test_IC", "model 1 test IC", +1, None)]
)
COST_METRICS = [
    ("model1_depth", "model 1 transpiled depth"),
    ("model1_2q", "model 1 two-qubit gates"),
    ("model3_depth", "model 3 transpiled depth"),
    ("model3_2q", "model 3 two-qubit gates"),
]


def _barh(ax, names, vals, errs, title, direction, base_val):
    y = np.arange(len(names))
    colours = []
    for v in vals:
        if v != v or base_val != base_val:
            colours.append("0.7")
        elif (v - base_val) * direction > 0:
            colours.append("#2e7d32")          # better than baseline
        elif (v - base_val) * direction < 0:
            colours.append("#c62828")          # worse
        else:
            colours.append("#546e7a")
    ax.barh(y, vals, xerr=errs, color=colours, height=0.65,
            error_kw={"ecolor": "0.35", "elinewidth": 1, "capsize": 2})
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7)
    ax.invert_yaxis()
    if base_val == base_val:
        ax.axvline(base_val, color="0.25", ls="--", lw=1)
    ax.set_title(f"{title}  ({'higher' if direction > 0 else 'lower'} is better)",
                 fontsize=9)
    ax.grid(axis="x", alpha=0.3)


def compare_ablation(root: Path, rows: list) -> pd.DataFrame:
    """Write the comparison table, the deltas against the baseline and the plots."""
    df = pd.DataFrame(rows)
    df.to_csv(root / "ablation_summary.csv", index=False)
    ok = df[df["status"] == "ok"] if "status" in df else df
    if ok.empty:
        return df

    base = ok[ok["arm"].str.startswith("00_")]
    base = base.iloc[0] if len(base) else None
    names = ok["arm"].tolist()

    # deltas against the baseline
    deltas = [{"arm": r["arm"], "changed": r.get("changed", "")} for _, r in ok.iterrows()]
    for col, label, direction, _ in COMPARE_METRICS:
        if col not in ok:
            continue
        b = float(base[col]) if base is not None and col in base else float("nan")
        for d, (_, r) in zip(deltas, ok.iterrows()):
            v = r.get(col, float("nan"))
            d[col] = v
            if v == v and b == b:
                d[f"{col}_delta"] = v - b
                d[f"{col}_better"] = bool((v - b) * direction > 0)
    ddf = pd.DataFrame(deltas)
    ddf.to_csv(root / "ablation_deltas.csv", index=False)

    # metric panels
    present = [m for m in COMPARE_METRICS if m[0] in ok and ok[m[0]].notna().any()]
    if present:
        n = len(present)
        cols = 3
        rows_n = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows_n, cols, figsize=(13, 2.6 * rows_n))
        axes = np.atleast_1d(axes).ravel()
        for ax, (col, label, direction, errcol) in zip(axes, present):
            vals = ok[col].astype(float).to_numpy()
            errs = (ok[errcol].astype(float).to_numpy()
                    if errcol and errcol in ok else None)
            b = float(base[col]) if base is not None and col in base else float("nan")
            _barh(ax, names, vals, errs, label, direction, b)
        for ax in axes[len(present):]:
            ax.axis("off")
        fig.suptitle("Ablation: metrics against the baseline (dashed line)",
                     fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(root / "ablation_metrics.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

    # circuit cost
    cost = [m for m in COST_METRICS if m[0] in ok and ok[m[0]].notna().any()]
    if cost:
        fig, axes = plt.subplots(1, len(cost), figsize=(4.2 * len(cost), 3.4))
        axes = np.atleast_1d(axes).ravel()
        for ax, (col, label) in zip(axes, cost):
            vals = ok[col].astype(float).to_numpy()
            b = float(base[col]) if base is not None and col in base else float("nan")
            _barh(ax, names, vals, None, label, -1, b)
        fig.suptitle("Ablation: circuit cost", fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(root / "ablation_cost.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

    # overlaid SPSA loss curves
    curves = {}
    for arm in names:
        for model in ("model1", "model3"):
            f = root / arm / model / "loss_history.csv"
            if f.exists():
                try:
                    curves.setdefault(model, {})[arm] = pd.read_csv(f)["loss"].to_numpy()
                except Exception:
                    pass
    if curves:
        fig, axes = plt.subplots(1, len(curves), figsize=(7.5 * len(curves), 4.2),
                                 squeeze=False)
        for ax, (model, per_arm) in zip(axes[0], curves.items()):
            for arm, h in per_arm.items():
                w = max(1, len(h) // 20)
                smooth = np.convolve(h, np.ones(w) / w, mode="valid")
                ax.plot(np.arange(len(smooth)), smooth, lw=2.0 if arm.startswith("00_")
                        else 1.1, label=arm, alpha=1.0 if arm.startswith("00_") else 0.8)
            ax.set_xlabel("SPSA epoch"); ax.set_ylabel("MMD loss")
            ax.set_title(f"{model} loss, moving average"); ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        plt.tight_layout()
        fig.savefig(root / "ablation_loss_curves.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

    return ddf


def print_ablation_table(df: pd.DataFrame, ddf: pd.DataFrame) -> None:
    print("\n" + "=" * 110)
    print("  ABLATION SUMMARY")
    print("=" * 110)
    cols = [c for c in ("arm", "changed", "status", "model3_depth", "model3_2q",
                        "model3_esp", "model3_best_epoch", "model3_best_NN_Cond_Acc",
                        "model3_best_raw_CNN_Acc", "model3_best_raw_BFD",
                        "model3_loss_tail_mean", "model3_NN_Cond_Acc",
                        "model3_raw_CNN_Acc", "model3_raw_BFD", "model3_raw_Recall",
                        "model3_raw_HMean", "qpu_s", "wall_s") if c in df.columns]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if ddf is not None and not ddf.empty:
        print("\n  BEST ARM PER METRIC")
        print("-" * 110)
        for col, label, direction, errcol in COMPARE_METRICS:
            if col not in ddf or ddf[col].notna().sum() == 0:
                continue
            idx = ddf[col].idxmax() if direction > 0 else ddf[col].idxmin()
            best = ddf.loc[idx]
            note = ""
            if errcol and errcol in df.columns:
                sd = df.loc[df["arm"] == best["arm"], errcol]
                if len(sd) and sd.iloc[0] == sd.iloc[0]:
                    note = f"   (arm noise sd {float(sd.iloc[0]):.4f})"
            print(f"  {label:<34} {best['arm']:<18} {float(best[col]):>10.4f}{note}")
        print("-" * 110)
        print("  Single seed per arm, so treat any gap smaller than the noise sd as a tie.")
        print("  Novelty alone is misleading: a generator producing noise scores near 100%.")
        print("  Read it together with Recall, and prefer raw_ over cnn_.")
        print("  Conditioning: use NN_Cond_Acc or raw_CNN_Acc, chance is 50%. The old")
        print("  cnn_CNN_Acc is gone; it read 100% even for a generator with zero")
        print("  conditioning, because the CNN scored the samples it had just picked.")
    print("=" * 110)


# --- 19. Pipeline ---

# stage 0 device and frozen calibration, 1 emulated arms, 2 selection, 3 QPU run;
# a rerun of the same command resumes
SELECT_METRICS = [("model3_best_NN_Cond_Acc", +1), ("model3_best_raw_CNN_Acc", +1),
                  ("model3_best_raw_BFD", -1), ("model3_best_raw_HMean", +1)]


def apply_pipeline_defaults(cfg: Cfg) -> Cfg:
    upd = {k: v for k, v in PIPELINE_DEFAULTS.items() if k not in cfg.explicit}
    for k, v in PIPELINE_FORCED.items():
        if k in cfg.explicit and getattr(cfg, k) != v:
            log(f"pipeline: {k} is fixed to {v}; ignoring the flag")
    upd.update(PIPELINE_FORCED)
    out = resolve_cfg(replace(cfg, **upd), 3)
    if out.mmd_lambda <= 0:
        log("WARNING: --mmd-lambda 0 turns Gap-Matching MMD into plain MMD")
    return out


def discover_target(cfg: Cfg):
    """(name, processor type, use_fractional) of the stage-3 device, or None."""
    try:
        service = get_service(cfg)
    except Exception as exc:  # noqa: BLE001
        log(f"no IBM Quantum credentials ({exc.__class__.__name__}: {exc})")
        return None
    fam, rev = cfg.target_family.lower(), str(cfg.target_revision)
    if cfg.backend:
        be = service.backend(cfg.backend)
        pt = processor_type(be)
        if pt.get("family", "").lower() != fam or pt.get("revision") != rev:
            log(f"NOTE: --backend {be.name} is {pt.get('family', '?')} "
                f"r{pt.get('revision', '?')}, not {cfg.target_family} r{rev}; "
                f"using it as asked")
        pool = [(be, pt)]
    else:
        try:
            cands = service.backends(simulator=False, operational=True,
                                     min_num_qubits=14)
        except Exception as exc:  # noqa: BLE001
            log(f"could not list backends ({exc})")
            return None
        table = [(b, processor_type(b)) for b in cands]
        for b, pt in table:
            log(f"  available: {b.name:<18} {pt.get('family', '?')} "
                f"r{pt.get('revision', '?')}  {b.num_qubits} qubits")
        fam_hits = [(b, pt) for b, pt in table if pt.get("family", "").lower() == fam]
        pool = [(b, pt) for b, pt in fam_hits if pt.get("revision") == rev] or fam_hits
        if not pool:
            log(f"no {cfg.target_family} backend on this account; pass --backend "
                f"to choose another device explicitly")
            return None
        if pool[0][1].get("revision") != rev:
            log(f"WARNING: no {cfg.target_family} r{rev} on this account; using "
                f"r{pool[0][1].get('revision')}")

    def pending(bp):
        try:
            return bp[0].status().pending_jobs
        except Exception:  # noqa: BLE001
            return 1 << 30

    be, pt = min(pool, key=pending)
    return _open_target(service, be, pt, cfg)


def _open_target(service, be, pt, cfg: Cfg):
    """Reopen with fractional gates when the device has native RZZ."""
    frac = False
    if cfg.fractional in ("auto", "on"):
        try:
            bf = service.backend(be.name, use_fractional_gates=True)
            if "rzz" in bf.target.operation_names:
                be, frac = bf, True
        except Exception:  # noqa: BLE001
            pass
    rep, rng = rep_delay_info(be)
    log(f"device: {be.name} ({pt.get('family', '?')} r{pt.get('revision', '?')}, "
        f"{be.num_qubits} qubits, native fractional RZZ: {'yes' if frac else 'no'}, "
        f"reset: {'yes' if 'reset' in be.target.operation_names else 'no'}, "
        f"rep delay default {rep * 1e6 if rep else float('nan'):.0f} us"
        + (f", range {rng[0] * 1e6:.0f}-{rng[1] * 1e6:.0f} us)" if rng else ")"))
    return be, pt, frac


def device_projection(cfg: Cfg, backend) -> dict:
    """Cost and expected quality of stage 3 on this device, using hw_line."""
    import contextlib
    import io as _io
    cfg = resolve_cfg(cfg, 3)
    hcfg = replace(cfg, hardware=True, noisy=False, emulate=False, schedule="none")
    with contextlib.redirect_stdout(_io.StringIO()):
        topo = make_topology("hw_line", 7, 7, cfg.line_pattern, backend)
        qc, pv = build_circuit(topo, cfg.depth3, 7, use_reset=False, use_encoding=False,
                               record_rows=list(range(7)), entangler=cfg.entangler,
                               final_u3=cfg.final_u3, label_gate=cfg.label_gate)
        tqc, *_ = transpile_once(qc, backend, hcfg, topo, "hardware", pv)
    esp = (tqc.metadata or {}).get("esp") or {}
    cost = QpuCost(hcfg, backend, esp.get("duration_s"))
    tr, ev, fin = 4 * cfg.spsa_avg * cfg.m3_shots, 2 * cfg.m3_gen_shots, 4 * cfg.m3_final_gen
    per_epoch = cost(tr) + cost(ev) / cfg.eval_every
    minutes = (cfg.hw_epochs * per_epoch + cost(fin)) / 60.0
    room = cfg.qpu_budget_min * 60.0 - cost(fin)
    fit = int(max(0.0, room) // per_epoch) if cfg.qpu_budget_min > 0 else cfg.hw_epochs
    return {"device": backend.name, "esp": float(esp.get("esp", float("nan"))),
            "per_epoch_s": per_epoch, "minutes": minutes,
            "epochs_in_budget": min(fit, cfg.hw_epochs),
            "fits": cfg.qpu_budget_min <= 0 or minutes <= cfg.qpu_budget_min,
            "cost": cost.describe()}


def choose_device(cfg: Cfg, target):
    """The target, unless the fallback is better for this experiment."""
    cands = [target]
    if cfg.fallback_backend and cfg.fallback_backend != target[0].name:
        try:
            service = get_service(cfg)
            fb = service.backend(cfg.fallback_backend)
            cands.append(_open_target(service, fb, processor_type(fb), cfg))
        except Exception as exc:  # noqa: BLE001
            log(f"fallback {cfg.fallback_backend} unavailable ({exc}); keeping the target")
    proj = []
    for c in cands:
        try:
            proj.append(device_projection(cfg, c[0]))
        except Exception as exc:  # noqa: BLE001
            log(f"projection on {c[0].name} failed ({exc.__class__.__name__}: {exc})")
            proj.append(None)
    print("\n" + "=" * 100)
    print(f"  STAGE 0: device for stage 3 ({cfg.hw_epochs} epochs, spsa_avg "
          f"{cfg.spsa_avg} x {cfg.m3_shots} shots, budget {cfg.qpu_budget_min:g} min)")
    print("=" * 100)
    for p in proj:
        if p:
            print(f"  {p['device']:<16} ESP/shot {p['esp']:.4f}   {p['per_epoch_s']:6.2f} s/epoch"
                  f"   {cfg.hw_epochs} epochs = {p['minutes']:7.0f} min   in budget: "
                  f"{p['epochs_in_budget']} epochs\n  {'':<16} {p['cost']}")
    print("=" * 100)
    if len(cands) < 2 or proj[0] is None or proj[1] is None:
        return target, proj

    def key(p):
        return (p["fits"], p["epochs_in_budget"], round(p["esp"], 4))

    pick = 1 if key(proj[1]) > key(proj[0]) else 0
    why = ("it fits the budget and the target does not" if proj[pick]["fits"] and
           not proj[1 - pick]["fits"] else
           "more epochs inside the budget" if proj[pick]["epochs_in_budget"] !=
           proj[1 - pick]["epochs_in_budget"] else "higher success probability per shot")
    if pick == 1:
        log(f"stage 3 device: {cands[1][0].name} instead of {target[0].name}: {why}")
    else:
        log(f"stage 3 device: {target[0].name} (the fallback is not better)")
    return cands[pick], proj


def _stage1_worker(cfg: Cfg, log_path: str) -> None:
    fh = open(log_path, "a", buffering=1)
    sys.stdout = sys.stderr = fh
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    try:
        backend, kind = open_backend(cfg, min_qubits=14)
        run_once(cfg, Path(cfg.out), backend, kind, None, quiet=True)
    except BaseException:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        fh.flush()
        raise SystemExit(1)


def _arm_progress(arm_out: Path) -> int:
    try:
        with open(arm_out / "state.pkl", "rb") as f:
            return int(pickle.load(f)["epoch"]) + 1
    except Exception:  # noqa: BLE001
        return 0


def run_stage1(cfg: Cfg, root: Path, arms: list, snap: Path) -> list:
    import multiprocessing as mp
    from multiprocessing.connection import wait as mp_wait

    s1 = root / "stage1"
    todo = [a for a in arms if not (s1 / a[0] / "run_summary.json").exists()]
    for a in arms:
        if a not in todo:
            log(f"stage 1: {a[0]} already finished, reusing it")
    ncpu = os.cpu_count() or 1
    gpu = aer_device(cfg) == "GPU"
    par = cfg.stage1_parallel or (len(todo) if (ncpu >= 8 or gpu) else 1)
    par = max(1, min(par, max(1, len(todo))))
    threads = cfg.sim_threads or max(1, ncpu // par)
    base = replace(cfg, pipeline=False, ablation=False, hardware=False, noisy=True,
                   emulate=True, schedule="alap", calib_snapshot=str(snap), fake="",
                   calibrate_from="", epochs=cfg.stage1_epochs, yes=True, resume=True,
                   qpu_budget_min=0.0, sim_threads=threads,
                   spsa_avg=cfg.stage1_spsa_avg or cfg.spsa_avg)
    if todo:
        log(f"stage 1: {len(todo)} arms x {cfg.stage1_epochs} epochs, spsa_avg "
            f"{base.spsa_avg} x {cfg.m3_shots} shots, {par} at a time, {threads} Aer "
            f"threads each, noise={cfg.sim_noise}, device={'GPU' if gpu else 'CPU'}")
    ctx = mp.get_context("spawn")
    queue, running, t_start = list(todo), {}, {}
    while queue or running:
        while queue and len(running) < par:
            name, note, ov = queue.pop(0)
            arm_out = s1 / name
            arm_out.mkdir(parents=True, exist_ok=True)
            p = ctx.Process(target=_stage1_worker, name=name,
                            args=(replace(base, out=str(arm_out), **ov),
                                  str(arm_out / "run.log")))
            p.start()
            running[name], t_start[name] = p, time.time()
            log(f"stage 1: {name} started (pid {p.pid}), log {arm_out / 'run.log'}")
        timed_out = not mp_wait([p.sentinel for p in running.values()], timeout=1800)
        for name, p in list(running.items()):
            if p.is_alive():
                if not timed_out:
                    continue
                done = _arm_progress(s1 / name)
                el = time.time() - t_start[name]
                eta = (el / done * (cfg.stage1_epochs - done) / 3600) if done else float("nan")
                log(f"stage 1: {name} epoch {done}/{cfg.stage1_epochs}, "
                    f"{el / 3600:.1f} h in, ~{eta:.1f} h left")
                continue
            p.join()
            ok = (s1 / name / "run_summary.json").exists()
            log(f"stage 1: {name} {'finished' if ok else f'FAILED (exit {p.exitcode})'}"
                f" after {(time.time() - t_start[name]) / 3600:.1f} h")
            del running[name]

    rows = []
    for name, note, ov in arms:
        row = {"arm": name, "note": note,
               "changed": ", ".join(f"{k}={v}" for k, v in ov.items()) or "-"}
        f = s1 / name / "run_summary.json"
        if f.exists():
            row.update(ablation_row(json.loads(f.read_text())))
        else:
            row["status"] = f"failed: see {s1 / name / 'run.log'}"
        rows.append(row)
    ddf = compare_ablation(s1, rows)
    print_ablation_table(pd.DataFrame(rows), ddf)
    return rows


def select_winner(rows: list, how: str):
    df = pd.DataFrame([r for r in rows if r.get("status") == "ok"])
    if df.empty:
        raise SystemExit("stage 1 left no finished arm; see stage1/*/run.log")
    if how == "rank":
        cols = [(c, d) for c, d in SELECT_METRICS if c in df and df[c].notna().any()]
        if not cols:
            raise SystemExit("no best-checkpoint metrics in stage 1; see run.log")
        ranks = pd.DataFrame({c: (df[c].astype(float) * -d).rank(na_option="bottom")
                              for c, d in cols})
        df["select_score"] = ranks.mean(axis=1)
        rule = "mean rank over " + ", ".join(c.replace("model3_", "") for c, _ in cols)
    else:
        col = {"NN_Cond_Acc": "model3_best_NN_Cond_Acc",
               "raw_BFD": "model3_best_raw_BFD", "loss": "model3_best_loss"}[how]
        sign = -1.0 if how == "NN_Cond_Acc" else 1.0
        df["select_score"] = sign * df[col].astype(float)
        rule = f"{'max' if sign < 0 else 'min'} {col}"
    esp = df["model3_esp"].astype(float) if "model3_esp" in df else pd.Series(0.0, index=df.index)
    df["_tie"] = -esp.fillna(0.0)
    df = df.sort_values(["select_score", "_tie"]).reset_index(drop=True)
    return df.iloc[0].to_dict(), df, rule + "; ties -> higher estimated success probability"


def run_stage3(cfg: Cfg, root: Path, target, topology: str):
    be, pt, frac = target
    out3 = root / f"stage3_{be.name}_{topology}"
    if (out3 / "run_summary.json").exists():
        log(f"stage 3 already finished: {out3}")
        return json.loads((out3 / "run_summary.json").read_text())
    hcfg = replace(cfg, pipeline=False, ablation=False, hardware=True,
                   backend=be.name, topology=topology, noisy=False, emulate=False,
                   schedule="none", calib_snapshot="", fake="", calibrate_from="",
                   fractional="on" if frac else "off", epochs=cfg.hw_epochs,
                   yes=True, resume=True, out=str(out3))
    for attempt in range(cfg.hw_max_restarts + 1):
        try:
            backend, kind = open_backend(hcfg, min_qubits=14)
            summary = run_once(hcfg, out3, backend, kind, None, quiet=True)
            if summary:
                print_summary(summary, out3, kind)
                return summary
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001
            wait = min(1800, 60 * 2 ** min(attempt, 5))
            log(f"stage 3 interrupted ({exc.__class__.__name__}: {exc}); resuming "
                f"from state.pkl in {wait // 60} min (attempt {attempt + 1}/"
                f"{cfg.hw_max_restarts}). Rerunning the same command resumes too.")
            time.sleep(wait)
    raise SystemExit("stage 3: out of restarts; rerun the same command to resume")


def run_pipeline(cfg: Cfg, root: Path) -> None:
    cfg = apply_pipeline_defaults(cfg)
    root.mkdir(parents=True, exist_ok=True)
    (root / "pipeline_config.json").write_text(json.dumps(asdict(cfg), indent=2,
                                                          default=str))
    log(f"pipeline: depth {cfg.depth3}, spsa_avg {cfg.spsa_avg}, lr {cfg.m3_lr}, "
        f"eval every {cfg.eval_every}, FFF on, Gap-Matching MMD lambda "
        f"{cfg.mmd_lambda}, label gate {cfg.label_gate}, final U3 layer on, "
        f"twirling {'on' if cfg.twirling else 'off'}")

    # stage 0: device and frozen calibration
    target = discover_target(cfg)
    if target is not None:
        choice = root / "device_choice.json"
        if choice.exists():
            prev = json.loads(choice.read_text())
            if prev.get("device") != target[0].name:
                try:
                    service = get_service(cfg)
                    be = service.backend(prev["device"])
                    target = _open_target(service, be, processor_type(be), cfg)
                    log(f"stage 0: keeping the device chosen before: {be.name}")
                except Exception as exc:  # noqa: BLE001
                    log(f"stage 0: earlier choice {prev.get('device')} unavailable "
                        f"({exc}); using {target[0].name}")
        else:
            target, proj = choose_device(cfg, target)
            choice.write_text(json.dumps({"device": target[0].name,
                                          "projections": proj}, indent=2, default=str))
    snap = root / "stage1" / "calibration.pkl"
    if snap.exists():
        _, blob = load_calibration(str(snap))
        log(f"stage 1 calibration: reusing the snapshot of {blob['name']} taken "
            f"{blob.get('saved')}")
        if target is not None and blob["name"] != target[0].name:
            log(f"WARNING: stage 1 was emulated on {blob['name']} but stage 3 runs on "
                f"{target[0].name}. Every arm is SWAP-free on both lattices, so the "
                f"ranking usually transfers; delete {snap.parent} to redo stage 1.")
    elif target is not None:
        freeze_calibration(target[0], snap)
        log(f"stage 1 calibration: froze {target[0].name} as {snap}")
    else:
        from qiskit_ibm_runtime import fake_provider
        name = cfg.fake or "miami"
        cls = getattr(fake_provider, "Fake" + "".join(
            w.capitalize() for w in name.replace("ibm_", "").split("_")))
        be = cls()
        freeze_calibration(be, snap)
        pt = processor_type(be)
        log(f"stage 1 calibration: offline {be.name} ({pt.get('family')} "
            f"r{pt.get('revision')}); no {cfg.target_family} r{cfg.target_revision} "
            f"snapshot ships with qiskit-ibm-runtime, this is the closest stand-in")
        try:        # projected device choice from the snapshots
            choose_device(replace(cfg, fallback_backend=""), (be, pt, False))
            if cfg.fallback_backend:
                fb = getattr(fake_provider, "Fake" + "".join(
                    w.capitalize() for w in cfg.fallback_backend.replace(
                        "ibm_", "").split("_")))()
                p = device_projection(cfg, fb)
                log(f"offline reference: {fb.name} would need {p['minutes']:.0f} min "
                    f"({p['per_epoch_s']:.2f} s/epoch, ESP {p['esp']:.4f})")
        except Exception as exc:  # noqa: BLE001
            log(f"offline projection skipped ({exc})")

    # stages 1 and 2
    arms = select_arms(cfg.arms)
    rows = run_stage1(cfg, root, arms, snap)
    win, table, rule = select_winner(rows, cfg.select_by)
    topology = next(ov.get("topology", "hw_line") for n, _, ov in arms if n == win["arm"])
    keep = [c for c in ("arm", "select_score", "model3_esp", "model3_best_epoch",
                        "model3_best_NN_Cond_Acc", "model3_best_raw_CNN_Acc",
                        "model3_best_raw_BFD", "model3_best_raw_HMean",
                        "model3_best_loss") if c in table]
    table[keep].to_csv(root / "stage2_selection.csv", index=False)
    (root / "WINNER.json").write_text(json.dumps(
        {"arm": win["arm"], "topology": topology, "rule": rule,
         "table": table[keep].to_dict(orient="records")}, indent=2, default=float))
    print("\n" + "=" * 90)
    print(f"  STAGE 2: selection ({rule})")
    print("=" * 90)
    print(table[keep].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n  winner: {win['arm']}, --topology {topology}")
    print("=" * 90)

    # stage 3
    if target is None:
        log("stage 3 needs IBM Quantum credentials (QiskitRuntimeService"
            ".save_account(...)). Stages 1-2 are saved; rerun the same command "
            "once logged in and it continues from here.")
        return
    log(f"stage 3: {topology} on {target[0].name}, {cfg.hw_epochs} epochs, QPU "
        f"budget {cfg.qpu_budget_min:g} min")
    run_stage3(cfg, root, target, topology)


# --- 20. CLI ---

def main() -> None:
    cfg = parse_args()
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)

    if cfg.noisy and cfg.hardware:
        raise SystemExit("--noisy is for local simulation; drop --hardware")
    if cfg.noisy and not (cfg.fake or cfg.calibrate_from):
        raise SystemExit("--noisy needs --fake ibm_fez or --calibrate-from <backend>")

    if cfg.rescore:
        rescore_model3(cfg, out)
        return

    if cfg.pipeline:
        run_pipeline(cfg, out)
        return

    if cfg.eval_only and not cfg.load_params:
        raise SystemExit("--eval-only needs --load-params")

    if cfg.ablation:
        run_ablation(cfg, out)
        return

    if cfg.hardware and cfg.exec_mode == "session":
        log("WARNING: --mode session bills wall clock, not execution time")
    backend, kind = open_backend(cfg, min_qubits=14)
    if kind == "hardware" and cfg.only in (0, 1):
        try:
            if "rzz" in backend.target.operation_names:
                log("NOTE: model 1 uses mid-circuit reset while this backend was "
                    "opened with fractional gates. If the service rejects that "
                    "combination, rerun with --fractional off.")
        except Exception:
            pass
    if cfg.noisy:
        log("NOTE: --dd and --no-twirling have no effect in local simulation; "
            "both are applied server-side by the Runtime.")

    summary = run_once(cfg, out, backend, kind)
    if summary:
        print_summary(summary, out, kind)


if __name__ == "__main__":
    main()
