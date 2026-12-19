#!/usr/bin/env python3
"""Reg.H memory scaling experiment on n+n qubits (n = 4..7) with a scan-based simulator.

usage: python scaling_experiment.py {search,run,status,verify,collect} [--cpu] [--x64]
"""

# --- 1. Imports and environment ---
import os
import sys

########################################################################
# --cpu and GPU preallocation are set here, before JAX is imported.
########################################################################
if "--cpu" in sys.argv:
    os.environ["JAX_PLATFORMS"] = "cpu"
# allocate GPU memory on demand so the measured peak is the real usage
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import csv
import json
import math
import signal
import subprocess
import time
import traceback
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, random
import optax

if "--x64" in sys.argv:
    jax.config.update("jax_enable_x64", True)
########################################################################
# All matmuls run at HIGHEST precision; TF32 breaks deep circuits.
########################################################################
jax.config.update("jax_default_matmul_precision", "highest")
HIGH = lax.Precision.HIGHEST

HERE = os.path.dirname(os.path.abspath(__file__))

# --- 2. Adjustable parameters ---
########################################################################
# Experiment settings; most can be overridden on the command line.
########################################################################
N_LIST            = [4, 5, 6, 7]   # n+n qubits
EPOCHS            = 5000           # training epochs (one cosine period)
LR                = "auto"         # number or "auto" = min(LR_MAX, LR_KAPPA / sqrt(n_params))
LR_MAX            = 0.05
LR_KAPPA          = 3.0            # n=4, depth 2048: lr 0.05 diverges, 0.01 converges
MIN_LR_FRAC       = 0.01           # final lr = initial lr * this
LR_GUARD_EPOCH    = 100            # divergence check; on divergence restart with lr / 3
LR_MAX_RETRIES    = 3
SEED              = 42

# depth selection
DEPTH_POLICY      = "max"          # "max": up to the limit, "threshold": multiple of the parameter threshold
THRESHOLD_MULT    = 1.5            # used with DEPTH_POLICY="threshold"
MAX_DEPTH_CAP     = 2048           # hard upper limit
MIN_DEPTH         = 4
DEPTH_ROUND       = 4              # depth is rounded down to a multiple of this
TIME_BUDGET_HOURS = 3.0            # time budget per training run
GPU_MEM_SAFETY    = 0.60           # fraction of device memory to use
HOST_FREE_MIN_GB  = 6.0            # checkpoint and stop below this free host RAM
PROBE_DEPTHS      = (8, 32, 128)   # depths probed for the memory and time curves

# run
RUN_CONTROL       = True           # also train the Reg.H-reset control
REMAT             = False          # True: about 1/4 memory, 0.75x speed
CKPT_EVERY        = 100            # epochs
FLUSH_EVERY       = 10             # epochs between CSV flushes
PRINT_EVERY       = 50

# logging
DIST_EVERY        = 250            # epochs between distribution and hidden-amplitude dumps
SAMPLED_EVERY     = 500            # epochs between sampled evaluations
SAMPLED_SHOTS     = 1024
SAMPLED_CHUNK     = 256
OUT_DIR           = "scaling_results"

TINY = 1e-30
MODELS = ("memory", "control")

# child process exit codes
EXIT_OK, EXIT_HOSTMEM, EXIT_GPU_OOM, EXIT_ERROR, EXIT_STOPPED = 0, 3, 4, 5, 6


# --- 3. Command line ---
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Reg.H memory scaling experiment")
    ap.add_argument("cmd", nargs="?", default="run",
                    choices=["run", "search", "status", "verify",
                             "_search_one", "_train_one", "collect"])
    ap.add_argument("--n", type=int, nargs="*", default=None, help="list of n (default N_LIST)")
    ap.add_argument("--model", choices=MODELS, default="memory")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", default=str(LR), help='number or "auto"')
    ap.add_argument("--min-lr-frac", type=float, default=MIN_LR_FRAC)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--policy", choices=["max", "threshold"], default=DEPTH_POLICY)
    ap.add_argument("--threshold-mult", type=float, default=THRESHOLD_MULT)
    ap.add_argument("--max-depth", type=int, default=MAX_DEPTH_CAP)
    ap.add_argument("--depth", type=int, default=None, help="fix this depth, skip the search")
    ap.add_argument("--budget-hours", type=float, default=TIME_BUDGET_HOURS)
    ap.add_argument("--mem-safety", type=float, default=GPU_MEM_SAFETY)
    ap.add_argument("--host-free-min-gb", type=float, default=HOST_FREE_MIN_GB)
    ap.add_argument("--probe-depths", type=int, nargs="*", default=list(PROBE_DEPTHS))
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--remat", action="store_true", default=REMAT)
    ap.add_argument("--ckpt-every", type=int, default=CKPT_EVERY)
    ap.add_argument("--dist-every", type=int, default=DIST_EVERY)
    ap.add_argument("--sampled-every", type=int, default=SAMPLED_EVERY)
    ap.add_argument("--shots", type=int, default=SAMPLED_SHOTS)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--redo-search", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="ignore the GPU and run on CPU")
    ap.add_argument("--x64", action="store_true", help="complex128 (twice the memory)")
    a = ap.parse_args(argv)
    a.n = a.n if a.n else list(N_LIST)
    a.out = os.path.abspath(a.out)
    return a


def child_argv(a, cmd, n, model=None):
    """Command line that passes the parent's settings to a child process."""
    v = [sys.executable, "-u", os.path.abspath(__file__), cmd, "--n", str(n),
         "--epochs", str(a.epochs), "--lr", str(a.lr), "--min-lr-frac", repr(a.min_lr_frac),
         "--seed", str(a.seed), "--policy", a.policy,
         "--threshold-mult", repr(a.threshold_mult), "--max-depth", str(a.max_depth),
         "--budget-hours", repr(a.budget_hours), "--mem-safety", repr(a.mem_safety),
         "--host-free-min-gb", repr(a.host_free_min_gb),
         "--ckpt-every", str(a.ckpt_every), "--dist-every", str(a.dist_every),
         "--sampled-every", str(a.sampled_every), "--shots", str(a.shots),
         "--out", a.out, "--probe-depths"] + [str(d) for d in a.probe_depths]
    if model:
        v += ["--model", model]
    if a.depth:
        v += ["--depth", str(a.depth)]
    for flag, on in (("--no-control", a.no_control), ("--remat", a.remat),
                     ("--redo-search", a.redo_search), ("--cpu", a.cpu), ("--x64", a.x64)):
        if on:
            v.append(flag)
    return v


# --- 4. System memory ---
def mem_available_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    return float("nan")


def rss_gb(pid="self"):
    try:
        with open("/proc/{}/status".format(pid)) as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    return float("nan")


def device_mem():
    """(bytes_in_use, peak_bytes_in_use, bytes_limit) on GPU, None on CPU."""
    try:
        s = jax.devices()[0].memory_stats()
    except Exception:
        s = None
    if not s:
        return None
    return (s.get("bytes_in_use", 0), s.get("peak_bytes_in_use", 0), s.get("bytes_limit", 0))


# --- 5. Problem definition ---
def _ring(ws):
    if len(ws) < 2:
        return []
    if len(ws) == 2:
        return [(ws[0], ws[1])]
    return [(ws[i], ws[(i + 1) % len(ws)]) for i in range(len(ws))]


class Problem:
    """n+n qubits, input 0...0, target 2**t; wire 0 is the MSB of a state index."""

    def __init__(self, n):
        self.n = n
        self.T = n
        self.Q = 2 * n
        self.dD = 2 ** n
        self.dH = 2 ** n
        Dw, Hw = list(range(n)), list(range(n, 2 * n))
        self.ent_pairs = _ring(Dw) + _ring(Hw) + [(Dw[i], Hw[i]) for i in range(n)]
        self.n_ent = len(self.ent_pairs)
        self.per_layer = 3 * self.Q + self.n_ent
        self.X = np.zeros(self.T, np.int32)
        self.Y = np.array([2 ** t for t in range(self.T)], np.int32)
        # exact p(target) = 1 at every step: 2*(dD*dH - dH) real equations per step
        self.equations = 2 * self.T * (self.dD * self.dH - self.dH)
        self.depth_threshold = int(math.ceil(self.equations / self.per_layer))
        self.control_floor = math.log(self.T)
        # best memoryless model puts 1/T on each target: ratio ceiling (2^n - 1) / (T - 1)
        self.control_ratio_ceiling = (self.dD - 1) / max(self.T - 1, 1)

        N = self.dD * self.dH
        idx = np.arange(N)
        bits = (idx[None, :] >> (self.Q - 1 - np.arange(self.Q))[:, None]) & 1
        z = 1 - 2 * bits
        self.zz = np.stack([z[a] * z[b] for a, b in self.ent_pairs]).reshape(
            self.n_ent, self.dD, self.dH).astype(np.float32)

        dbits = (np.arange(self.dD)[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1   # (dD, n) MSB first
        self.dbits = dbits
        tbits = dbits[self.Y]                                                            # (T, n)
        self.target_bits = tbits
        self.bit_match = (dbits[None, :, :] == tbits[:, None, :]).astype(np.float32)   # (T, dD, n)
        self.ham = (n - self.bit_match.sum(-1)).astype(np.int32)                        # (T, dD)
        self.ham_onehot = (self.ham[..., None] == np.arange(n + 1)).astype(np.float32)  # (T, dD, n+1)
        self.target_mask = np.zeros((self.T, self.dD), bool)
        self.target_mask[np.arange(self.T), self.Y] = True

    def bits(self, v):
        # ket form so pandas / Excel do not read "0010" as an integer
        return "|" + format(int(v), "0{}b".format(self.n)) + ">"

    def n_params(self, depth):
        return depth * self.per_layer


def init_params(prob, depth, seed):
    """Same initialisation as model.init_params for a given seed."""
    k_rot, k_ent = random.split(random.PRNGKey(seed))
    rot = random.uniform(k_rot, (depth, prob.Q, 3), minval=0.0, maxval=2 * jnp.pi)
    ent = random.uniform(k_ent, (depth, prob.n_ent), minval=0.0, maxval=2 * jnp.pi)
    return {"rot": rot, "ent": ent}


def resolve_lr(a, prob, depth):
    """Learning rate, scaled by 1/sqrt(n_params) in auto mode."""
    if str(a.lr).lower() != "auto":
        return float(a.lr), "fixed"
    return min(LR_MAX, LR_KAPPA / math.sqrt(prob.n_params(depth))), \
        "auto: min({}, {}/sqrt(n_params))".format(LR_MAX, LR_KAPPA)


# --- 6. Simulator ---
def _cdtype():
    return jnp.complex128 if jax.config.jax_enable_x64 else jnp.complex64


def _rx(t, cdt):
    c = jnp.cos(t / 2).astype(cdt)
    s = jnp.sin(t / 2).astype(cdt)
    return jnp.stack([jnp.stack([c, -1j * s], -1), jnp.stack([-1j * s, c], -1)], -2)


def _rz(t, cdt):
    e = jnp.exp(-0.5j * t.astype(cdt))
    z = jnp.zeros_like(e)
    return jnp.stack([jnp.stack([e, z], -1), jnp.stack([z, jnp.conj(e)], -1)], -2)


def _kron_all(us):
    out = us[0]
    for i in range(1, us.shape[0]):
        out = jnp.kron(out, us[i])
    return out


class Engine:
    """Jitted functions for one (n, depth)."""

    def __init__(self, prob, depth, epochs, lr, min_lr_frac, remat=False):
        self.prob, self.depth = prob, depth
        n, T, dD, dH = prob.n, prob.T, prob.dD, prob.dH
        cdt = _cdtype()
        self.cdt = cdt
        zz = jnp.asarray(prob.zz)
        Xs = tuple(int(v) for v in prob.X)
        Ys = tuple(int(v) for v in prob.Y)
        tgt = jnp.asarray(prob.Y)
        tmask = jnp.asarray(prob.target_mask)
        ham1h = jnp.asarray(prob.ham_onehot)
        bmatch = jnp.asarray(prob.bit_match)
        H0 = jnp.zeros((dH,), cdt).at[0].set(1.0)
        self.H0 = H0

        def layer(S, xs):
            rot_l, ent_l = xs
            a, b, c = rot_l[:, 0], rot_l[:, 1], rot_l[:, 2]
            U = _rx(c, cdt) @ _rz(b, cdt) @ _rx(a, cdt)      # RX(a), then RZ(b), then RX(c)
            UD, UH = _kron_all(U[:n]), _kron_all(U[n:])
            S = jnp.matmul(jnp.matmul(UD, S, precision=HIGH), UH.T, precision=HIGH)
            ph = jnp.tensordot(ent_l, zz, axes=1, precision=HIGH)   # IsingZZ gates are diagonal and commute
            return S * jnp.exp(-0.5j * ph).astype(cdt), None

        body = jax.checkpoint(layer) if remat else layer

        def circuit(params, S0):
            S, _ = lax.scan(body, S0, (params["rot"], params["ent"]))
            return S

        def start_state(h, x):
            return jnp.zeros((dD, dH), cdt).at[x].set(h)

        def forward(params, use_memory):
            h = H0
            Ss, Ps, Hs = [], [], []
            for t in range(T):
                S = circuit(params, start_state(h, Xs[t]))
                p = jnp.sum(jnp.real(S * jnp.conj(S)), axis=1)     # Reg.D marginal; Reg.H is not measured
                Ss.append(S); Ps.append(p); Hs.append(h)
                if use_memory:
                    v = S[Ys[t]]
                    h = v / jnp.maximum(jnp.linalg.norm(v), TINY)
                else:
                    h = H0
            return jnp.stack(Ss), jnp.stack(Ps), jnp.stack(Hs), h

        def loss_fn(params, use_memory):
            Ss, Ps, Hs, hT = forward(params, use_memory)
            pt = Ps[jnp.arange(T), tgt]
            loss = -jnp.mean(jnp.log(jnp.clip(pt, 1e-10, 1.0)))
            return loss, (Ss, Ps, Hs, hT)

        offm = ~jnp.eye(T, dtype=bool)

        def metrics(Ss, Ps, Hs, hT):
            Ss, Ps, Hs, hT = (lax.stop_gradient(x) for x in (Ss, Ps, Hs, hT))
            # reported probabilities are renormalised (raw sum kept in p_sum); the loss is not
            raw_sum = Ps.sum(-1)
            Ps = Ps / raw_sum[:, None]
            pt = Ps[jnp.arange(T), tgt]
            others = jnp.where(tmask, 0.0, Ps)
            masked = jnp.where(tmask, -1.0, Ps)
            pc = jnp.clip(Ps, TINY, 1.0)
            # D-H entanglement from the Reg.D reduced density matrix before measurement
            rho = jnp.matmul(Ss, jnp.conj(jnp.swapaxes(Ss, -1, -2)), precision=HIGH)
            lam = jnp.clip(jnp.linalg.eigvalsh(rho), 0.0, None)
            lam = lam / jnp.maximum(lam.sum(-1, keepdims=True), TINY)
            lc = jnp.clip(lam, TINY, 1.0)
            # hidden states fed into each step
            M = jnp.matmul(jnp.conj(Hs), Hs.T, precision=HIGH)       # <h_i|h_j>
            ov = jnp.real(M * jnp.conj(M))
            mu = jnp.clip(jnp.linalg.eigvalsh(M), 0.0, None)
            return {
                "Ps": Ps,
                "p_target": pt,
                "p_sum": raw_sum,
                "p_others_mean": others.sum(-1) / (dD - 1),
                "p_others_max": masked.max(-1),
                "competitor": masked.argmax(-1),
                "rank": 1 + jnp.sum(Ps > pt[:, None], -1),
                "argmax": Ps.argmax(-1),
                "entropy_bits": -jnp.sum(jnp.where(Ps > 0, Ps * jnp.log2(pc), 0.0), -1),
                "ham_mass": jnp.einsum("td,tdk->tk", Ps, ham1h),
                "bit_acc": jnp.einsum("td,tdj->tj", Ps, bmatch),
                "ent_dh_bits": -jnp.sum(jnp.where(lam > 1e-12, lam * jnp.log2(lc), 0.0), -1),
                "schmidt_pr": 1.0 / jnp.maximum(jnp.sum(lam ** 2, -1), TINY),
                "overlap": ov,
                "ov_off_max": jnp.max(jnp.where(offm, ov, -1.0)),
                "ov_off_mean": jnp.sum(jnp.where(offm, ov, 0.0)) / max(T * (T - 1), 1),
                "hidden_pr": mu.sum() ** 2 / jnp.maximum(jnp.sum(mu ** 2), TINY),
                "hidden_in": Hs,
                "hidden_final": hT,
            }

        def _norm(tree):
            return jnp.sqrt(sum(jnp.sum(jnp.real(x * jnp.conj(x))) for x in jax.tree_util.tree_leaves(tree)))

        def measure_inner(params, use_memory):
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, use_memory)
            m = metrics(*aux)
            g = jnp.concatenate([grads["rot"].ravel(), grads["ent"].ravel()])
            m.update({
                "loss": loss,
                "grad_norm": jnp.linalg.norm(g),
                "grad_norm_rot": jnp.linalg.norm(grads["rot"]),
                "grad_norm_ent": jnp.linalg.norm(grads["ent"]),
                "grad_var": jnp.var(g),
                "grad_absmean": jnp.mean(jnp.abs(g)),
                "grad_absmax": jnp.max(jnp.abs(g)),
                "param_norm": _norm(params),
            })
            return m, grads

        self.lr = lr
        self.schedule = optax.cosine_decay_schedule(
            init_value=lr, decay_steps=max(epochs, 1), alpha=min_lr_frac)
        self.opt = optax.adam(self.schedule)
        opt = self.opt

        @partial(jax.jit, static_argnames=("use_memory",))
        def train_step(params, opt_state, use_memory):
            m, grads = measure_inner(params, use_memory)
            updates, opt_state = opt.update(grads, opt_state, params)
            m["update_norm"] = _norm(updates)
            return optax.apply_updates(params, updates), opt_state, m

        @partial(jax.jit, static_argnames=("use_memory",))
        def measure(params, use_memory):
            m, _ = measure_inner(params, use_memory)
            m["update_norm"] = jnp.array(jnp.nan)
            return m

        def sample_one(params, key, use_memory):
            h = H0
            keys = random.split(key, T)
            outs = []
            for t in range(T):
                S = circuit(params, start_state(h, Xs[t]))
                p = jnp.sum(jnp.real(S * jnp.conj(S)), axis=1)
                d = random.categorical(keys[t], jnp.log(jnp.clip(p, TINY, 1.0)))
                outs.append(d)
                if use_memory:
                    v = jnp.take(S, d, axis=0)
                    h = v / jnp.maximum(jnp.linalg.norm(v), TINY)
                else:
                    h = H0
            return jnp.stack(outs)

        self.sample_batch = jax.jit(jax.vmap(sample_one, in_axes=(None, 0, None)),
                                    static_argnums=(2,))
        self.train_step = train_step
        self.measure = measure
        self.loss_fn = loss_fn
        self.forward = forward


def xla_peak_bytes(compiled):
    try:
        ma = compiled.memory_analysis()
        if isinstance(ma, (list, tuple)):
            ma = ma[0]
        if ma is None:
            return float("nan")
        return float(ma.argument_size_in_bytes + ma.output_size_in_bytes
                     + ma.temp_size_in_bytes - ma.alias_size_in_bytes)
    except Exception:
        return float("nan")


# --- 7. Files and CSV ---
def fmt(x):
    if isinstance(x, (bool, np.bool_)):
        return int(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if math.isnan(x):
            return "nan"
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return "%.9g" % x
    return x


class Sink:
    def __init__(self, path, header):
        self.path, self.header = path, header
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        self.f = open(path, "a", newline="")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(header)

    def put(self, row):
        self.w.writerow([fmt(v) for v in row])

    def flush(self):
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self):
        self.flush()
        self.f.close()


def truncate_csv(path, before_epoch):
    """Drop rows with epoch >= before_epoch when resuming."""
    if not os.path.exists(path):
        return
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r, None)
        if header is None or "epoch" not in header:
            return
        k = header.index("epoch")
        rows = [row for row in r if row and len(row) == len(header) and int(row[k]) < before_epoch]
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


HEAD = {
    "epoch_metrics": [
        "n", "model", "depth", "epoch", "lr", "loss", "control_floor",
        "joint_prob", "log10_joint_prob",
        "p_target_min", "p_target_mean", "p_target_geomean",
        "ratio_min", "ratio_geomean", "log10_ratio_geomean",
        "n_steps_argmax_correct", "all_argmax_correct",
        "entropy_bits_mean", "ent_dh_bits_mean", "schmidt_pr_mean",
        "hidden_overlap_offdiag_max", "hidden_overlap_offdiag_mean",
        "hidden_min_trace_distance", "hidden_participation_ratio",
        "p_sum_max_dev",
        "grad_norm", "grad_norm_rot", "grad_norm_ent", "grad_var", "grad_absmean", "grad_absmax",
        "update_norm", "param_norm",
        "delta_loss", "delta_joint_prob", "delta_p_target_mean", "delta_log10_ratio_geomean",
        "epoch_time_s", "wall_time_s", "gpu_mem_in_use_gb", "gpu_mem_peak_gb", "host_rss_gb",
    ],
    "step_metrics": [
        "n", "model", "depth", "epoch", "step", "target_index", "target_bits",
        "p_target", "p_others_mean", "ratio", "log10_ratio",
        "p_others_max", "competitor_index", "competitor_bits", "ratio_vs_max_other", "margin",
        "target_rank", "argmax_index", "argmax_bits", "argmax_correct",
        "nll", "entropy_bits", "entropy_norm", "ent_dh_bits", "schmidt_pr", "p_sum",
        "delta_p_target", "delta_ratio", "ratio_growth", "delta_log10_ratio",
    ],
    "hamming_mass": ["n", "model", "depth", "epoch", "step", "hamming", "mass"],
    "bit_accuracy": ["n", "model", "depth", "epoch", "step", "bit", "target_bit", "p_correct"],
    "hidden_overlap": ["n", "model", "depth", "epoch", "i", "j", "overlap"],
    "distributions": ["n", "model", "depth", "epoch", "step", "index", "bits", "prob",
                      "is_target", "hamming"],
    "hidden_amplitudes": ["n", "model", "depth", "epoch", "into_step", "basis", "basis_bits",
                          "re", "im", "abs2"],
    "sampled_eval": ["n", "model", "depth", "epoch", "step", "shots", "exact_seq_acc_sampled",
                     "joint_prob_exact", "marginal_acc", "first_error_frac", "greedy_match"],
    "sampled_sequences": ["n", "model", "depth", "epoch", "rank", "sequence", "count", "frac",
                          "is_target"],
}


class RunPaths:
    def __init__(self, out, n, model):
        self.root = os.path.join(out, "n{}".format(n))
        self.dir = os.path.join(self.root, model)
        os.makedirs(self.dir, exist_ok=True)
        self.search = os.path.join(self.root, "search.json")
        self.ckpt = os.path.join(self.dir, "checkpoint.npz")
        self.done = os.path.join(self.dir, "done.json")
        self.meta = os.path.join(self.dir, "meta.json")
        self.final = os.path.join(self.dir, "params_final.npz")

    def csv(self, name):
        return os.path.join(self.dir, name + ".csv")


def log_line(out, msg):
    os.makedirs(out, exist_ok=True)
    line = "[{}] {}".format(time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(os.path.join(out, "progress.log"), "a") as f:
        f.write(line + "\n")


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


# --- 8. Depth search ---
def probe(prob, depth, a, run_steps=True, seconds=2.0):
    eng = Engine(prob, depth, a.epochs, resolve_lr(a, prob, depth)[0], a.min_lr_frac, remat=a.remat)
    params = init_params(prob, depth, a.seed)
    opt_state = eng.opt.init(params)
    t0 = time.time()
    compiled = eng.train_step.lower(params, opt_state, use_memory=True).compile()
    res = {"depth": depth, "compile_s": time.time() - t0,
           "pred_bytes": xla_peak_bytes(compiled),
           "host_avail_gb_after_compile": mem_available_gb(),
           "host_rss_gb_after_compile": rss_gb()}
    if run_steps:
        p, o, m = compiled(params, opt_state)
        jax.device_get(m)
        k, t1 = 0, time.time()
        while k < 3 or (time.time() - t1 < seconds and k < 200):
            p, o, m = compiled(p, o)
            jax.device_get(m)
            k += 1
        res["per_epoch_s"] = (time.time() - t1) / k
        res["steps_timed"] = k
        dm = device_mem()
        res["measured_peak_bytes"] = float(dm[1]) if dm else float("nan")
    return res, eng, params


def sampled_eval_seconds(eng, params, shots, chunk):
    """Estimated time of one sampled evaluation, timed on a small batch."""
    b = min(chunk, max(8, shots))
    keys = random.split(random.PRNGKey(0), b)
    eng.sample_batch(params, keys, True).block_until_ready()
    t0 = time.time()
    eng.sample_batch(params, keys, True).block_until_ready()
    return (time.time() - t0) * math.ceil(shots / b)


def epoch_sets(epochs, dist_every, sampled_every):
    base = [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700,
            1000, 1500, 2000, 3000, 5000, 7000, 10000]
    dist = {e for e in base if e <= epochs} | set(range(0, epochs + 1, max(dist_every, 1))) | {epochs}
    samp = {e for e in (0, 10, 50, 100, 200) if e <= epochs} \
        | set(range(0, epochs + 1, max(sampled_every, 1))) | {epochs}
    return dist, samp


def cmd_search_one(a, n):
    prob = Problem(n)
    paths = RunPaths(a.out, n, "memory")
    if os.path.exists(paths.search) and not a.redo_search:
        log_line(a.out, "n={} search exists: {}".format(n, paths.search))
        return EXIT_OK

    backend = jax.default_backend()
    dev = jax.devices()[0]
    dm = device_mem()
    if dm and dm[2] > 0:
        mem_kind, total_bytes = "device", float(dm[2])
    else:
        mem_kind, total_bytes = "host", mem_available_gb() * 1024 ** 3
    budget_bytes = a.mem_safety * total_bytes
    budget_s = a.budget_hours * 3600.0
    dist, samp = epoch_sets(a.epochs, a.dist_every, a.sampled_every)
    n_sampled = len(samp)
    log_line(a.out, "n={} ({} qubits) depth search | backend={} device={} | memory budget {:.1f}GB ({}) | time budget {:.2f}h".format(
        n, prob.Q, backend, getattr(dev, "device_kind", str(dev)), budget_bytes / 1024 ** 3,
        mem_kind, a.budget_hours))

    sink = Sink(os.path.join(a.out, "depth_search.csv"), [
        "timestamp", "n", "qubits", "depth", "kind", "n_params", "depth_threshold",
        "compile_s", "pred_mem_gb", "measured_peak_gb", "per_epoch_s",
        "projected_train_h", "budget_mem_gb", "budget_h", "host_avail_gb", "note"])

    def emit(r, kind, note=""):
        proj = r.get("per_epoch_s", float("nan")) * (a.epochs + 1) / 3600.0
        sink.put([time.strftime("%Y-%m-%dT%H:%M:%S"), n, prob.Q, r["depth"], kind,
                  prob.n_params(r["depth"]), prob.depth_threshold, r.get("compile_s", float("nan")),
                  r.get("pred_bytes", float("nan")) / 1024 ** 3,
                  r.get("measured_peak_bytes", float("nan")) / 1024 ** 3,
                  r.get("per_epoch_s", float("nan")), proj, budget_bytes / 1024 ** 3,
                  a.budget_hours, r.get("host_avail_gb_after_compile", float("nan")), note])
        sink.flush()

    if a.depth:
        D_star, binding = a.depth, "forced (--depth)"
        D_mem = D_time = float("nan")
        probes = []
    else:
        probes = []
        for D in sorted(set(a.probe_depths)):
            if mem_available_gb() < a.host_free_min_gb:
                log_line(a.out, "not enough free host RAM, search stopped")
                return EXIT_HOSTMEM
            r, _, _ = probe(prob, D, a)
            probes.append(r)
            emit(r, "probe")
            log_line(a.out, "  probe depth={:5d}: compile {:5.1f}s | XLA estimate {:8.3f}GB | {:.4f}s/epoch".format(
                D, r["compile_s"], r["pred_bytes"] / 1024 ** 3, r["per_epoch_s"]))

        Ds = np.array([r["depth"] for r in probes], float)
        mem = np.array([r["pred_bytes"] for r in probes], float)
        if np.all(np.isnan(mem)):
            mem = np.array([r["measured_peak_bytes"] for r in probes], float)
        if np.sum(~np.isnan(mem)) >= 2:
            ok = ~np.isnan(mem)
            b_m, a_m = np.polyfit(Ds[ok], mem[ok], 1)
            D_mem = math.floor((budget_bytes - a_m) / b_m) if b_m > 0 else float("inf")
        else:
            D_mem = float("inf")
        tt = np.array([r["per_epoch_s"] for r in probes], float)
        b_t, a_t = np.polyfit(Ds, tt, 1) if len(Ds) >= 2 else (tt[0] / Ds[0], 0.0)
        b_t = max(b_t, 1e-12)
        usable = budget_s / ((a.epochs + 1) * 1.08)
        D_time = math.floor((usable - a_t) / b_t)

        cands = {"memory": D_mem, "time": D_time}
        if a.policy == "threshold":
            cands["threshold"] = math.ceil(a.threshold_mult * prob.depth_threshold)
        cands["cap"] = a.max_depth
        binding = min(cands, key=lambda k: cands[k])
        D_star = int(max(MIN_DEPTH, (min(cands.values()) // DEPTH_ROUND) * DEPTH_ROUND))
        log_line(a.out, "  limits: memory={} time={} cap={}{}, depth {} (set by {})".format(
            D_mem, D_time, a.max_depth,
            " threshold={}".format(cands["threshold"]) if "threshold" in cands else "",
            D_star, binding))

    # verify the chosen depth: compile, check the prediction, run a few steps
    for attempt in range(5):
        if mem_available_gb() < a.host_free_min_gb:
            log_line(a.out, "not enough free host RAM, search stopped")
            return EXIT_HOSTMEM
        eng = Engine(prob, D_star, a.epochs, resolve_lr(a, prob, D_star)[0], a.min_lr_frac,
                     remat=a.remat)
        params = init_params(prob, D_star, a.seed)
        opt_state = eng.opt.init(params)
        t0 = time.time()
        compiled = eng.train_step.lower(params, opt_state, use_memory=True).compile()
        comp_s = time.time() - t0
        pred = xla_peak_bytes(compiled)
        if not math.isnan(pred) and pred > budget_bytes and not a.depth:
            emit({"depth": D_star, "compile_s": comp_s, "pred_bytes": pred}, "reject",
                 "XLA 예측이 예산 초과 -> 실행하지 않고 줄임")
            D_star = max(MIN_DEPTH, int(D_star * 0.8) // DEPTH_ROUND * DEPTH_ROUND)
            continue
        try:
            p, o, m = compiled(params, opt_state)
            jax.device_get(m)
            k, t1 = 0, time.time()
            while k < 3 or (time.time() - t1 < 3.0 and k < 100):
                p, o, m = compiled(p, o)
                jax.device_get(m)
                k += 1
            per_epoch = (time.time() - t1) / k
        except Exception as ex:          # GPU OOM arrives as a Python exception
            if "RESOURCE_EXHAUSTED" in str(ex) or "out of memory" in str(ex).lower():
                emit({"depth": D_star, "compile_s": comp_s, "pred_bytes": pred}, "reject",
                     "실행 중 OOM -> 줄임")
                D_star = max(MIN_DEPTH, int(D_star * 0.7) // DEPTH_ROUND * DEPTH_ROUND)
                continue
            raise
        dmm = device_mem()
        peak = float(dmm[1]) if dmm else float("nan")
        t_samp = sampled_eval_seconds(eng, params, a.shots, SAMPLED_CHUNK)
        proj_train_s = per_epoch * (a.epochs + 1) * 1.05 + n_sampled * t_samp + comp_s
        r = {"depth": D_star, "compile_s": comp_s, "pred_bytes": pred,
             "measured_peak_bytes": peak, "per_epoch_s": per_epoch,
             "host_avail_gb_after_compile": mem_available_gb()}
        over_mem = (not math.isnan(peak)) and peak > budget_bytes
        over_time = proj_train_s > budget_s * 1.10
        if a.depth or not (over_mem or over_time):
            emit(r, "chosen")
            break
        emit(r, "reject", "실측이 {} 예산 초과".format("메모리" if over_mem else "시간"))
        shrink = 0.8 if over_mem else min(0.95, budget_s / proj_train_s)
        D_star = max(MIN_DEPTH, int(D_star * shrink) // DEPTH_ROUND * DEPTH_ROUND)
        binding = "memory (measured)" if over_mem else "time (measured)"

    runs = 2 if not a.no_control else 1
    res = {
        "n": n, "qubits": prob.Q, "depth": D_star, "binding": binding, "policy": a.policy,
        "depth_limit_memory": D_mem, "depth_limit_time": D_time, "depth_cap": a.max_depth,
        "depth_threshold": prob.depth_threshold, "n_params": prob.n_params(D_star),
        "equations": prob.equations, "params_over_equations": prob.n_params(D_star) / prob.equations,
        "backend": backend, "device": getattr(dev, "device_kind", str(dev)),
        "mem_kind": mem_kind, "budget_mem_gb": budget_bytes / 1024 ** 3,
        "pred_mem_gb": pred / 1024 ** 3 if not math.isnan(pred) else None,
        "measured_peak_gb": peak / 1024 ** 3 if not math.isnan(peak) else None,
        "compile_s": comp_s, "per_epoch_s": per_epoch, "sampled_eval_s": t_samp,
        "n_sampled_evals": n_sampled, "epochs": a.epochs,
        "projected_train_hours": proj_train_s / 3600.0,
        "projected_total_hours_for_n": proj_train_s * runs / 3600.0,
        "budget_hours": a.budget_hours, "remat": a.remat, "x64": a.x64,
        "lr_planned": resolve_lr(a, prob, D_star)[0],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    write_json(paths.search, res)
    log_line(a.out, "n={}: depth {} (params {} / equations {} = {:.2f}x) | memory {} | {:.3f}s/epoch | one run {:.2f}h".format(
        n, D_star, res["n_params"], prob.equations, res["params_over_equations"],
        "{:.2f}GB".format(res["measured_peak_gb"]) if res["measured_peak_gb"] is not None
        else ("XLA {:.2f}GB".format(res["pred_mem_gb"]) if res["pred_mem_gb"] is not None else "?"),
        per_epoch, res["projected_train_hours"]))
    sink.close()
    return EXIT_OK


# --- 9. Training ---
_STOP = {"flag": False, "count": 0}


def _on_signal(signum, frame):
    _STOP["count"] += 1
    _STOP["flag"] = True
    if _STOP["count"] >= 3:
        raise KeyboardInterrupt


def save_ckpt(path, params, opt_state, epoch, prev, wall):
    leaves = jax.tree_util.tree_leaves(opt_state)
    d = {"rot": np.asarray(params["rot"]), "ent": np.asarray(params["ent"]),
         "epoch": np.array(epoch), "wall": np.array(wall), "n_opt": np.array(len(leaves))}
    for i, leaf in enumerate(leaves):
        d["opt_{}".format(i)] = np.asarray(leaf)
    for k, v in (prev or {}).items():
        d["prev_" + k] = np.asarray(v)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, path)


def load_ckpt(path, template_opt):
    z = np.load(path)
    params = {"rot": jnp.asarray(z["rot"]), "ent": jnp.asarray(z["ent"])}
    treedef = jax.tree_util.tree_structure(template_opt)
    leaves = [jnp.asarray(z["opt_{}".format(i)]) for i in range(int(z["n_opt"]))]
    opt_state = jax.tree_util.tree_unflatten(treedef, leaves)
    prev = {k[5:]: z[k] for k in z.files if k.startswith("prev_")}
    return params, opt_state, int(z["epoch"]), (prev or None), float(z["wall"])


def cmd_train_one(a, n, model):
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    prob = Problem(n)
    paths = RunPaths(a.out, n, model)
    if os.path.exists(paths.done):
        log_line(a.out, "n={} {} already done".format(n, model))
        return EXIT_OK
    if a.depth:
        depth = a.depth
    else:
        if not os.path.exists(paths.search):
            log_line(a.out, "n={} search.json missing, run search first".format(n))
            return EXIT_ERROR
        depth = int(read_json(paths.search)["depth"])

    # lr is stored on disk so a resumed run uses the same value
    lr_path = os.path.join(paths.dir, "lr_state.json")
    if os.path.exists(lr_path):
        st = read_json(lr_path)
    else:
        lr0, rule = resolve_lr(a, prob, depth)
        st = {"lr": lr0, "rule": rule, "attempt": 0, "history": []}
        write_json(lr_path, st)

    while True:
        rc, why = _train_attempt(a, prob, paths, depth, model, st)
        if rc != "RESTART":
            return rc
        k = st["attempt"]
        dst = os.path.join(paths.dir, "failed_lr_attempts", "attempt{}_lr{:.4g}".format(k, st["lr"]))
        os.makedirs(dst, exist_ok=True)
        for f in list(HEAD) + ["checkpoint", "meta"]:
            for src in (paths.csv(f), os.path.join(paths.dir, f + ".npz"),
                        os.path.join(paths.dir, f + ".json")):
                if os.path.exists(src):
                    os.replace(src, os.path.join(dst, os.path.basename(src)))
        st["history"].append({"attempt": k, "lr": st["lr"], "reason": why})
        if k + 1 > LR_MAX_RETRIES:
            write_json(lr_path, st)
            log_line(a.out, "n={} {}: still diverging after lowering lr {} times, giving up".format(n, model, LR_MAX_RETRIES))
            return EXIT_ERROR
        st["lr"] = st["lr"] / 3.0
        st["attempt"] = k + 1
        write_json(lr_path, st)
        log_line(a.out, "n={} {}: diverged ({}), restarting with lr {:.4g} (previous attempt in {})".format(
            n, model, why, st["lr"], dst))


def _guard_verdict(csv_path, G, floor):
    """Divergence check on the first G epochs: no progress and a rising loss."""
    with open(csv_path, newline="") as f:
        L = np.array([float(r["loss"]) for r in csv.DictReader(f)][:G])
    if len(L) < G or not np.all(np.isfinite(L)):
        return (not np.all(np.isfinite(L))), "loss 가 NaN/inf"
    L0 = L[0]
    progress = (L0 - L[-10:].mean()) / max(L0 - floor, 1e-9)
    rise = float(np.mean(np.diff(L[G // 2:]) > 0))
    bad = progress < 0.25 and rise > 0.3
    return bad, "epoch {}: progress {:.2f} (발산 기준 <0.25), loss 상승 비율 {:.2f} (발산 기준 >0.3)".format(
        G, progress, rise)


def _train_attempt(a, prob, paths, depth, model, st):
    n = prob.n
    lr = float(st["lr"])
    use_memory = model == "memory"
    T = prob.T
    G = min(LR_GUARD_EPOCH, a.epochs // 2)

    eng = Engine(prob, depth, a.epochs, lr, a.min_lr_frac, remat=a.remat)
    params = init_params(prob, depth, a.seed)
    opt_state = eng.opt.init(params)
    start, prev, wall0 = 0, None, 0.0
    if os.path.exists(paths.ckpt):
        params, opt_state, start, prev, wall0 = load_ckpt(paths.ckpt, opt_state)
        if int(params["rot"].shape[0]) != depth:
            log_line(a.out, "checkpoint depth ({}) != current depth ({}), starting over".format(
                params["rot"].shape[0], depth))
            params = init_params(prob, depth, a.seed)
            opt_state = eng.opt.init(params)
            start, prev, wall0 = 0, None, 0.0
        for name in HEAD:
            truncate_csv(paths.csv(name), start)
        if start:
            log_line(a.out, "n={} {} resuming from epoch {}".format(n, model, start))
    elif start == 0:
        for name in HEAD:
            if os.path.exists(paths.csv(name)):
                os.remove(paths.csv(name))

    write_json(paths.meta, {
        "n": n, "qubits": prob.Q, "model": model, "depth": depth, "epochs": a.epochs,
        "lr": lr, "lr_rule": st["rule"], "lr_attempt": st["attempt"],
        "min_lr": lr * a.min_lr_frac, "schedule": "cosine_decay (optax) over all epochs",
        "optimizer": "adam", "seed": a.seed, "init": "uniform[0, 2pi) for all angles",
        "n_params": prob.n_params(depth), "equations": prob.equations,
        "depth_threshold": prob.depth_threshold, "control_floor": prob.control_floor,
        "control_ratio_ceiling": prob.control_ratio_ceiling,
        "ent_pairs": prob.ent_pairs, "inputs": [prob.bits(v) for v in prob.X],
        "targets": [prob.bits(v) for v in prob.Y],
        "bit_convention": "bit j = data wire j, MSB first. target at step t has its 1 at bit n-1-t",
        "probability_convention": "reported probabilities are |amp|^2 / sum|amp|^2 (float32 norm drift "
                                  "kept in p_sum / p_sum_max_dev); training loss uses unnormalized p "
                                  "exactly as the PennyLane reference does",
        "remat": a.remat, "x64": a.x64, "backend": jax.default_backend(),
        "device": getattr(jax.devices()[0], "device_kind", str(jax.devices()[0])),
    })

    S = {k: Sink(paths.csv(k), h) for k, h in HEAD.items()}
    dist_epochs, samp_epochs = epoch_sets(a.epochs, a.dist_every, a.sampled_every)
    base = [n, model, depth]
    tb = [prob.bits(v) for v in prob.Y]

    def sampled(epoch, params):
        keys = random.split(random.PRNGKey(10_000 + epoch), a.shots)
        outs = []
        for i in range(0, a.shots, SAMPLED_CHUNK):
            outs.append(np.asarray(eng.sample_batch(params, keys[i:i + SAMPLED_CHUNK], use_memory)))
        seqs = np.concatenate(outs, 0)                         # (shots, T)
        hit = seqs == prob.Y[None, :]
        exact = float(np.mean(np.all(hit, 1)))
        first_err = np.where(np.all(hit, 1), T, np.argmax(~hit, 1))
        return seqs, hit, exact, first_err

    def write_epoch(epoch, m, lr, dt, wall, prev, sampled_res):
        pt = np.asarray(m["p_target"], np.float64)
        om = np.asarray(m["p_others_mean"], np.float64)
        ratio = pt / np.maximum(om, 1e-300)
        lratio = np.log10(np.maximum(ratio, 1e-300))
        joint = float(np.prod(pt))
        ljoint = float(np.sum(np.log10(np.maximum(pt, 1e-300))))
        amax = np.asarray(m["argmax"])
        correct = amax == prob.Y
        loss = float(m["loss"])
        dm = device_mem()
        ov_max = float(m["ov_off_max"])
        # one epoch row
        pv = prev or {}
        def d(key, cur):
            return cur - float(pv[key]) if key in pv else float("nan")
        S["epoch_metrics"].put(base + [
            epoch, lr, loss, prob.control_floor, joint, ljoint,
            pt.min(), pt.mean(), float(np.exp(np.mean(np.log(np.maximum(pt, 1e-300))))),
            ratio.min(), float(10 ** lratio.mean()), float(lratio.mean()),
            int(correct.sum()), bool(correct.all()),
            float(np.mean(m["entropy_bits"])), float(np.mean(m["ent_dh_bits"])),
            float(np.mean(m["schmidt_pr"])),
            ov_max, float(m["ov_off_mean"]), math.sqrt(max(0.0, 1.0 - min(ov_max, 1.0))),
            float(m["hidden_pr"]), float(np.max(np.abs(np.asarray(m["p_sum"]) - 1.0))),
            float(m["grad_norm"]), float(m["grad_norm_rot"]), float(m["grad_norm_ent"]),
            float(m["grad_var"]), float(m["grad_absmean"]), float(m["grad_absmax"]),
            float(m["update_norm"]), float(m["param_norm"]),
            d("loss", loss), d("joint", joint), d("pmean", float(pt.mean())),
            d("lratio_mean", float(lratio.mean())),
            dt, wall, (dm[0] / 1024 ** 3) if dm else float("nan"),
            (dm[1] / 1024 ** 3) if dm else float("nan"), rss_gb(),
        ])
        # per-step rows
        prev_pt = pv.get("pt")
        prev_ratio = pv.get("ratio")
        Ps = np.asarray(m["Ps"], np.float64)
        for t in range(T):
            comp = int(m["competitor"][t])
            pomax = float(m["p_others_max"][t])
            S["step_metrics"].put(base + [
                epoch, t, int(prob.Y[t]), tb[t],
                pt[t], om[t], ratio[t], lratio[t],
                pomax, comp, prob.bits(comp), pt[t] / max(pomax, 1e-300), pt[t] - pomax,
                int(m["rank"][t]), int(amax[t]), prob.bits(amax[t]), bool(correct[t]),
                -math.log(max(pt[t], 1e-300)), float(m["entropy_bits"][t]),
                float(m["entropy_bits"][t]) / n, float(m["ent_dh_bits"][t]),
                float(m["schmidt_pr"][t]), float(m["p_sum"][t]),
                (pt[t] - prev_pt[t]) if prev_pt is not None else float("nan"),
                (ratio[t] - prev_ratio[t]) if prev_ratio is not None else float("nan"),
                (ratio[t] / prev_ratio[t]) if prev_ratio is not None else float("nan"),
                (lratio[t] - math.log10(max(prev_ratio[t], 1e-300))) if prev_ratio is not None else float("nan"),
            ])
            hm = np.asarray(m["ham_mass"][t])
            for k in range(n + 1):
                S["hamming_mass"].put(base + [epoch, t, k, hm[k]])
            ba = np.asarray(m["bit_acc"][t])
            for j in range(n):
                S["bit_accuracy"].put(base + [epoch, t, j, int(prob.target_bits[t, j]), ba[j]])
        ov = np.asarray(m["overlap"])
        for i in range(T):
            for j in range(i + 1, T):
                S["hidden_overlap"].put(base + [epoch, i, j, ov[i, j]])
        # distributions and hidden amplitudes on selected epochs
        if epoch in dist_epochs:
            for t in range(T):
                for i in range(prob.dD):
                    S["distributions"].put(base + [epoch, t, i, prob.bits(i), Ps[t, i],
                                                   bool(i == prob.Y[t]), int(prob.ham[t, i])])
            Hin = np.asarray(m["hidden_in"])
            hs = [Hin[t] for t in range(T)] + [np.asarray(m["hidden_final"])]
            for t, h in enumerate(hs):
                for i in range(prob.dH):
                    S["hidden_amplitudes"].put(base + [epoch, t, i, prob.bits(i),
                                                       float(np.real(h[i])), float(np.imag(h[i])),
                                                       float(np.abs(h[i]) ** 2)])
        # sampled evaluation
        if sampled_res is not None:
            seqs, hit, exact, first_err = sampled_res
            for t in range(T):
                S["sampled_eval"].put(base + [epoch, t, a.shots, exact, joint,
                                              float(hit[:, t].mean()),
                                              float(np.mean(first_err == t)), bool(correct.all())])
            keys_, counts = np.unique([" ".join(prob.bits(v) for v in row) for row in seqs],
                                      return_counts=True)
            order = np.argsort(-counts)[:20]
            tgt_s = " ".join(tb)
            for r_, i in enumerate(order):
                S["sampled_sequences"].put(base + [epoch, r_ + 1, keys_[i], int(counts[i]),
                                                   counts[i] / len(seqs), keys_[i] == tgt_s])
        return {"pt": pt, "ratio": ratio, "loss": loss, "joint": joint,
                "pmean": float(pt.mean()), "lratio_mean": float(lratio.mean())}

    def flush_all():
        for s in S.values():
            s.flush()

    log_line(a.out, "n={} {} training: depth {} | params {} | epoch {}..{} | backend {}".format(
        n, model, depth, prob.n_params(depth), start, a.epochs, jax.default_backend()))
    t_run = time.time()
    e = start
    ep_times = []
    try:
        while e < a.epochs:
            if _STOP["flag"]:
                flush_all()
                save_ckpt(paths.ckpt, params, opt_state, e, prev, wall0 + time.time() - t_run)
                log_line(a.out, "stop signal, saving checkpoint at epoch {} and exiting".format(e))
                return EXIT_STOPPED, None
            if e > start and e % a.ckpt_every == 0:
                flush_all()
                save_ckpt(paths.ckpt, params, opt_state, e, prev, wall0 + time.time() - t_run)
            if e % 10 == 0 and mem_available_gb() < a.host_free_min_gb:
                flush_all()
                save_ckpt(paths.ckpt, params, opt_state, e, prev, wall0 + time.time() - t_run)
                log_line(a.out, "free host RAM {:.1f}GB < {:.1f}GB, checkpoint and stop (WSL guard)".format(
                    mem_available_gb(), a.host_free_min_gb))
                return EXIT_HOSTMEM, None
            sres = sampled(e, params) if e in samp_epochs else None
            t0 = time.time()
            new_params, new_opt, m = eng.train_step(params, opt_state, use_memory)
            m = jax.device_get(m)
            dt = time.time() - t0
            ep_times.append(dt)
            prev = write_epoch(e, m, float(eng.schedule(e)), dt, wall0 + time.time() - t_run, prev, sres)
            params, opt_state = new_params, new_opt
            e += 1
            if not math.isfinite(prev["loss"]):
                return "RESTART", "epoch {} 에서 loss 가 NaN/inf".format(e - 1)
            if G >= 20 and e == G and start < G:        # divergence check, once
                S["epoch_metrics"].flush()
                bad, why = _guard_verdict(paths.csv("epoch_metrics"), G, prob.control_floor)
                if bad:
                    return "RESTART", why
                log_line(a.out, "n={} {} passed divergence guard (lr {:.4g}): {}".format(n, model, lr, why.split(": ", 1)[1]))
            if e % FLUSH_EVERY == 0:
                flush_all()
            if e % PRINT_EVERY == 0 or e == 1:
                recent = np.mean(ep_times[-PRINT_EVERY:])
                log_line(a.out, "n={} {:7s} ep {:5d}/{} loss {:.4f} | p(target) {} | ratio(geo) {:.3g} | joint {:.4f} | {:.3f}s/ep, {:.2f}h left".format(
                    n, model, e, a.epochs, prev["loss"],
                    " ".join("{:.3f}".format(v) for v in prev["pt"]),
                    10 ** prev["lratio_mean"], prev["joint"], recent,
                    recent * (a.epochs - e) / 3600.0))
        # final epoch, after a.epochs updates
        sres = sampled(a.epochs, params) if a.epochs in samp_epochs else None
        t0 = time.time()
        m = jax.device_get(eng.measure(params, use_memory))
        prev = write_epoch(a.epochs, m, float(eng.schedule(a.epochs)), time.time() - t0,
                           wall0 + time.time() - t_run, prev, sres)
        flush_all()
    except Exception as ex:
        flush_all()
        msg = str(ex)
        if "RESOURCE_EXHAUSTED" in msg or "out of memory" in msg.lower():
            log_line(a.out, "GPU OOM (n={} depth={}). The last checkpoint is kept; lower --max-depth and run search again".format(n, depth))
            return EXIT_GPU_OOM, None
        log_line(a.out, "error: {}\n{}".format(msg, traceback.format_exc()))
        return EXIT_ERROR, None
    finally:
        for s in S.values():
            try:
                s.close()
            except Exception:
                pass

    np.savez(paths.final, rot=np.asarray(params["rot"]), ent=np.asarray(params["ent"]))
    save_ckpt(paths.ckpt, params, opt_state, a.epochs, prev, wall0 + time.time() - t_run)
    fin = finalize(a, prob, paths, depth, model, wall0 + time.time() - t_run)
    fin.update({"lr": lr, "lr_rule": st["rule"], "lr_restarts": st["attempt"],
                "lr_history": st["history"]})
    write_json(paths.done, fin)
    log_line(a.out, "n={} {} done".format(n, model))
    return EXIT_OK, None


def finalize(a, prob, paths, depth, model, wall):
    """Summary and milestones read back from epoch_metrics.csv."""
    with open(paths.csv("epoch_metrics"), newline="") as f:
        rows = list(csv.DictReader(f))
    fl = lambda r, k: float(r[k])
    last = rows[-1]
    best = min(rows, key=lambda r: fl(r, "loss"))

    def first(pred):
        for r in rows:
            if pred(r):
                return int(r["epoch"])
        return None

    out = {
        "n": prob.n, "qubits": prob.Q, "model": model, "depth": depth,
        "n_params": prob.n_params(depth), "equations": prob.equations,
        "depth_threshold": prob.depth_threshold, "epochs": a.epochs,
        "control_floor": prob.control_floor,
        "control_ratio_ceiling": prob.control_ratio_ceiling,
        "final_loss": fl(last, "loss"), "final_joint_prob": fl(last, "joint_prob"),
        "final_p_target_min": fl(last, "p_target_min"),
        "final_p_target_mean": fl(last, "p_target_mean"),
        "final_ratio_min": fl(last, "ratio_min"),
        "final_ratio_geomean": fl(last, "ratio_geomean"),
        "final_all_argmax_correct": int(float(last["all_argmax_correct"])),
        "final_hidden_overlap_offdiag_max": fl(last, "hidden_overlap_offdiag_max"),
        "final_hidden_participation_ratio": fl(last, "hidden_participation_ratio"),
        "final_ent_dh_bits_mean": fl(last, "ent_dh_bits_mean"),
        "best_loss": fl(best, "loss"), "best_loss_epoch": int(best["epoch"]),
        "first_epoch_all_argmax_correct": first(lambda r: float(r["all_argmax_correct"]) >= 1),
        "first_epoch_below_control_floor": first(lambda r: fl(r, "loss") < prob.control_floor),
        "first_epoch_joint_ge_0.5": first(lambda r: fl(r, "joint_prob") >= 0.5),
        "first_epoch_joint_ge_0.9": first(lambda r: fl(r, "joint_prob") >= 0.9),
        "first_epoch_joint_ge_0.99": first(lambda r: fl(r, "joint_prob") >= 0.99),
        "first_epoch_pmin_ge_0.5": first(lambda r: fl(r, "p_target_min") >= 0.5),
        "first_epoch_pmin_ge_0.9": first(lambda r: fl(r, "p_target_min") >= 0.9),
        "wall_hours": wall / 3600.0,
        "max_gpu_mem_peak_gb": max((fl(r, "gpu_mem_peak_gb") for r in rows
                                    if r["gpu_mem_peak_gb"] not in ("nan", "")), default=None),
    }
    return out


# --- 10. Collection and status ---
def cmd_collect(a):
    """Merge per-run CSVs into all_*.csv and rebuild summary.csv."""
    for name in HEAD:
        parts = []
        for n in sorted(a.n):
            for model in MODELS:
                p = os.path.join(a.out, "n{}".format(n), model, name + ".csv")
                if os.path.exists(p) and os.path.getsize(p) > 0:
                    parts.append(p)
        if not parts:
            continue
        dst = os.path.join(a.out, "all_{}.csv".format(name))
        tmp = dst + ".tmp"
        with open(tmp, "w", newline="") as fo:
            wrote_header = False
            for p in parts:
                with open(p, newline="") as fi:
                    header = fi.readline()
                    if not wrote_header:
                        fo.write(header)
                        wrote_header = True
                    for line in fi:
                        fo.write(line)
        os.replace(tmp, dst)
    rows = []
    for n in sorted(a.n):
        sp = os.path.join(a.out, "n{}".format(n), "search.json")
        s = read_json(sp) if os.path.exists(sp) else {}
        for model in MODELS:
            dp = os.path.join(a.out, "n{}".format(n), model, "done.json")
            if os.path.exists(dp):
                r = read_json(dp)
                for k in ("binding", "depth_limit_memory", "depth_limit_time", "depth_cap",
                          "per_epoch_s", "measured_peak_gb", "pred_mem_gb", "device"):
                    r["search_" + k] = s.get(k)
                rows.append(r)
    if rows:
        keys = list(rows[0].keys())
        for r in rows[1:]:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(keys)
            for r in rows:
                w.writerow([fmt(r.get(k)) if r.get(k) is not None else "" for k in keys])
    return EXIT_OK


def print_plan(a):
    rows = []
    for n in a.n:
        sp = os.path.join(a.out, "n{}".format(n), "search.json")
        if os.path.exists(sp):
            rows.append(read_json(sp))
    if not rows:
        print("no plan")
        return
    print("=" * 108)
    print("{:>3} {:>6} {:>7} {:>9} {:>9} {:>9} {:>11} {:>10} {:>10} {:>9} {:>11}  {}".format(
        "n", "qubits", "depth", "D_mem", "D_time", "D_thresh", "params/eq", "mem_GB",
        "s/epoch", "train_h", "total_h(n)", "binding"))
    print("-" * 108)
    tot = 0.0
    for r in rows:
        mem = r.get("measured_peak_gb") or r.get("pred_mem_gb")
        print("{:>3} {:>6} {:>7} {:>9} {:>9} {:>9} {:>11.2f} {:>10} {:>10.4f} {:>9.2f} {:>11.2f}  {}".format(
            r["n"], r["qubits"], r["depth"], str(r["depth_limit_memory"]), str(r["depth_limit_time"]),
            r["depth_threshold"], r["params_over_equations"],
            "{:.2f}".format(mem) if mem is not None else "?",
            r["per_epoch_s"], r["projected_train_hours"], r["projected_total_hours_for_n"],
            r["binding"]))
        tot += r["projected_total_hours_for_n"]
    print("-" * 108)
    print("projected total: {:.1f} h   (D_mem = memory limit, D_time = time-budget limit, D_thresh = minimum depth for an exact solution)".format(tot))
    print("=" * 108)


def cmd_status(a):
    print_plan(a)
    for n in a.n:
        for model in MODELS:
            d = os.path.join(a.out, "n{}".format(n), model)
            if os.path.exists(os.path.join(d, "done.json")):
                r = read_json(os.path.join(d, "done.json"))
                print("n={} {:7s} done | depth {} | loss {:.4f} | joint {:.4f} | p_min {:.4f} | {:.2f}h".format(
                    n, model, r["depth"], r["final_loss"], r["final_joint_prob"],
                    r["final_p_target_min"], r["wall_hours"]))
            elif os.path.exists(os.path.join(d, "checkpoint.npz")):
                z = np.load(os.path.join(d, "checkpoint.npz"))
                print("n={} {:7s} running | checkpoint epoch {}".format(n, model, int(z["epoch"])))
    return EXIT_OK


# --- 11. Parent process ---
_CHILD = {"proc": None}


def _parent_signal(signum, frame):
    p = _CHILD["proc"]
    if p is not None and p.poll() is None:
        p.send_signal(signal.SIGTERM)
    _STOP["flag"] = True


def spawn(a, argv, label):
    log_line(a.out, "start {}".format(label))
    proc = subprocess.Popen(argv, cwd=HERE)
    _CHILD["proc"] = proc
    hard_min = a.host_free_min_gb / 2.0
    killed = False
    while proc.poll() is None:
        avail = mem_available_gb()
        if not math.isnan(avail) and avail < hard_min and not killed:
            log_line(a.out, "free host RAM {:.1f}GB < {:.1f}GB, killing child process (WSL guard)".format(avail, hard_min))
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            killed = True
        time.sleep(2)
    _CHILD["proc"] = None
    rc = proc.returncode
    log_line(a.out, "end {}: exit {}".format(label, rc))
    return EXIT_HOSTMEM if killed else rc


def cmd_search(a):
    signal.signal(signal.SIGTERM, _parent_signal)
    for n in a.n:
        if _STOP["flag"]:
            return EXIT_STOPPED
        rc = spawn(a, child_argv(a, "_search_one", n), "search n={}".format(n))
        if rc != EXIT_OK:
            log_line(a.out, "n={} search failed (exit {}), stopping here".format(n, rc))
            print_plan(a)
            return rc
    print_plan(a)
    return EXIT_OK


def cmd_run(a):
    signal.signal(signal.SIGTERM, _parent_signal)
    write_json(os.path.join(a.out, "run_config.json"), {k: v for k, v in vars(a).items()})
    rc = cmd_search(a)
    if rc != EXIT_OK:
        return rc
    models = ["memory"] + ([] if a.no_control else ["control"])
    for model in models:                 # memory model for all n first, then the control
        for n in a.n:
            if _STOP["flag"]:
                return EXIT_STOPPED
            rc = spawn(a, child_argv(a, "_train_one", n, model), "train n={} {}".format(n, model))
            cmd_collect(a)
            if rc == EXIT_OK:
                continue
            if rc in (EXIT_HOSTMEM, EXIT_STOPPED) or rc < 0:
                log_line(a.out, "interrupted (exit {}). Run the same command again to resume from the checkpoint.".format(rc))
                return rc
            log_line(a.out, "n={} {} failed (exit {}), moving on".format(n, model, rc))
    cmd_collect(a)
    log_line(a.out, "all done. See summary.csv and all_*.csv")
    return EXIT_OK


# --- 12. Verification against PennyLane ---
def cmd_verify(a):
    sys.path.insert(0, HERE)
    if not hasattr(jax.core, "is_concrete"):
        jax.core.is_concrete = lambda x: not isinstance(x, jax.core.Tracer)
    import model as pl_model

    worst = 0.0
    ok_all = True
    for n, D in ((2, 3), (3, 4), (4, 5)):
        pl_model.configure(seq_len=n, depth=D, total_epoch=10)
        prob = Problem(n)
        assert prob.ent_pairs == pl_model.ent_pairs, "coupling pair order differs"
        eng = Engine(prob, D, 10, 0.05, 0.01)
        ours = init_params(prob, D, 7)
        ref = {"ansatz": {"rot": ours["rot"], "ent": ours["ent"]}}
        for mem in (True, False):
            (l_ref, g_ref) = jax.value_and_grad(pl_model.sequence_loss)(
                ref, jnp.asarray(pl_model.X_seq), jnp.asarray(pl_model.Y_seq), mem)
            (l_our, aux), g_our = jax.value_and_grad(eng.loss_fn, has_aux=True)(ours, mem)
            P_ref, H_ref = pl_model.teacher_forced_trace(ref, use_memory=mem)
            P_our = np.asarray(aux[1])
            H_our = np.asarray(aux[2])
            gr = np.concatenate([np.ravel(g_ref["ansatz"]["rot"]), np.ravel(g_ref["ansatz"]["ent"])])
            go = np.concatenate([np.ravel(g_our["rot"]), np.ravel(g_our["ent"])])
            d_loss = abs(float(l_ref) - float(l_our))
            d_grad = float(np.max(np.abs(gr - go)) / max(np.max(np.abs(gr)), 1e-12))
            d_prob = float(np.max(np.abs(P_ref - P_our)))
            fid = min(float(np.abs(np.vdot(H_ref[t], H_our[t])) ** 2) for t in range(prob.T))
            ok = d_loss < 1e-4 and d_grad < 1e-3 and d_prob < 1e-5 and fid > 1 - 1e-5
            ok_all &= ok
            worst = max(worst, d_grad)
            print("n={} depth={} {:7s}: |dloss|={:.2e}  max|dgrad|/max|g|={:.2e}  max|dP|={:.2e}  min hidden fidelity={:.8f}  {}".format(
                n, D, "memory" if mem else "control", d_loss, d_grad, d_prob, fid,
                "OK" if ok else "MISMATCH"))
    print("\nresult: {}".format("matches PennyLane" if ok_all else "mismatches found"))
    return EXIT_OK if ok_all else EXIT_ERROR


# --- 13. Main ---
def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "verify":
        return cmd_verify(a)
    if a.cmd == "status":
        return cmd_status(a)
    if a.cmd == "collect":
        return cmd_collect(a)
    if a.cmd == "search":
        return cmd_search(a)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "_search_one":
        return cmd_search_one(a, a.n[0])
    if a.cmd == "_train_one":
        return cmd_train_one(a, a.n[0], a.model)
    return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
