"""Variational quantum RNN (vQRNN) baseline: 12 qubits, 78 parameters, exact density-matrix simulation in JAX."""
# --- 1. Imports and constants ---
from __future__ import annotations

import contextlib
import io
import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from common import N_PARAMS, N_TRAIN, rate_to_sym, require, z_signs

_REPO = Path(__file__).resolve().parents[3]        # repository root
if str(_REPO) not in sys.path:
    sys.path.append(str(_REPO))

from hqrnn.config.base import Config  # noqa: E402
from hqrnn.FFF_mode.controller import ModeController  # noqa: E402
from hqrnn.scheduler.scheduler import Scheduler  # noqa: E402

N_A, N_B, DEPTH, TAU = 6, 6, 2, 0.2
_HIGHEST = jax.lax.Precision.HIGHEST
_CHUNK = 32          # windows evolved together


# --- 2. Fixed entangler ---
def hamiltonian_coefficients(seed, n=N_A + N_B):
    """Coefficients a_j, J_jk of H_int, uniform in [-1, 1], from default_rng(seed)."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(-1.0, 1.0, n)
    J = np.zeros((n, n))
    J[np.triu_indices(n, k=1)] = rng.uniform(-1.0, 1.0, n * (n - 1) // 2)
    return a, J


def interaction_hamiltonian(a, J):
    """H_int = sum_j a_j X_j + sum_{j<k} J_jk Z_j Z_k as a dense real matrix."""
    n = len(a)
    idx = np.arange(2 ** n)
    z = np.ascontiguousarray(z_signs(n).T)                               # z[s, j] = <s|Z_j|s>
    H = np.zeros((2 ** n, 2 ** n))
    H[idx, idx] = np.einsum("sj,jk,sk->s", z, J, z)
    for j in range(n):
        H[idx, idx ^ (1 << (n - 1 - j))] = a[j]
    return H


def evolution_operator(H, tau=TAU):
    """exp(-i H_int tau) from the eigendecomposition of the real symmetric H_int (float64)."""
    w, Q = np.linalg.eigh(H)
    return (Q * np.cos(tau * w)) @ Q.T - 1j * ((Q * np.sin(tau * w)) @ Q.T)


def entangler(seed):
    """E = exp(-i H_int tau) of the 12-qubit model for `seed`: built in float64, used in complex64."""
    require(not jax.config.jax_enable_x64, "the vQRNN baseline runs in single precision (jax_enable_x64 off)")
    return jnp.asarray(evolution_operator(interaction_hamiltonian(*hamiltonian_coefficients(seed))))


def init_params():
    """Initial parameters: all angles 0, readout weights 1/6."""
    params = {"angles": jnp.zeros((DEPTH, N_A + N_B, 3)), "readout": jnp.full((N_B,), 1.0 / N_B)}
    require(sum(v.size for v in params.values()) == N_PARAMS, "the vQRNN must have 78 parameters")
    return params


# --- 3. Circuit ---
def dicke_isometry(n_b):
    """Dicke isometry D[2**n_b, n_b+1]; column k has k qubits in |1>."""
    weight = np.array([bin(b).count("1") for b in range(2 ** n_b)])
    D = np.zeros((2 ** n_b, n_b + 1))
    D[np.arange(2 ** n_b), weight] = 1.0 / np.sqrt([math.comb(n_b, k) for k in weight])
    return D


def _matmul(a, b):
    return jnp.matmul(a, b, precision=_HIGHEST)


def _einsum(subscripts, *operands):
    return jnp.einsum(subscripts, *operands, precision=_HIGHEST)


def _rx(t):
    """Rx(t) = exp(-i t X/2)."""
    c, s = jnp.cos(t / 2), -1j * jnp.sin(t / 2)
    return jnp.stack([jnp.stack([c, s], -1), jnp.stack([s, c], -1)], -2)


def _rz(t):
    """Rz(t) = exp(-i t Z/2)."""
    e = jnp.exp(-0.5j * t)
    return jnp.stack([jnp.stack([e, 0 * e], -1), jnp.stack([0 * e, e.conj()], -1)], -2)


def _u1(angles):
    """Rx(alpha) Rz(beta) Rx(gamma), angles [..., 3] to gates [..., 2, 2]."""
    return _matmul(_matmul(_rx(angles[..., 0]), _rz(angles[..., 1])), _rx(angles[..., 2]))


def _apply_gates(gates, x):
    """Apply (x)_j gates[j] to the leading index of x (dimension 2**m, qubit 0 most significant)."""
    m = gates.shape[0]
    tail = x.shape[1:]
    x = x.reshape((2,) * m + tail)
    for j in range(m):
        x = jnp.moveaxis(jnp.tensordot(gates[j], x, axes=((1,), (j,)), precision=_HIGHEST), 0, j)
    return x.reshape((2 ** m,) + tail)


def _isometry(E, angles):
    """W[2**N_A, 2**N_B, 2**N_A, N_B+1]: the circuit restricted to A (x) Sym(B)."""
    dim_a, dim_b = 2 ** N_A, 2 ** N_B
    gates = _u1(angles)                                                                # [DEPTH, 12, 2, 2]
    w = _matmul(E.reshape(-1, dim_a, dim_b), _apply_gates(gates[0, N_A:], dicke_isometry(N_B)))  # [2**12, dim_a, N_B+1]
    w = jnp.moveaxis(_apply_gates(jnp.swapaxes(gates[0, :N_A], -1, -2), jnp.moveaxis(w, 1, 0)), 0, 1)
    w = w.reshape(E.shape[0], dim_a * (N_B + 1))
    for layer in gates[1:]:
        w = _matmul(E, _apply_gates(layer, w))
    return w.reshape(dim_a, dim_b, dim_a, N_B + 1)


def _input_amplitudes(x):
    """Dicke-basis amplitudes c[..., N_B+1] of the input state Ry(arccos x) on every B qubit."""
    x = jnp.clip(x, -1.0, 1.0)[..., None]
    k = np.arange(N_B + 1)
    binom_sqrt = np.sqrt([math.comb(N_B, j) for j in k])
    return binom_sqrt * jnp.sqrt(0.5 * (1 + x)) ** (N_B - k) * jnp.sqrt(0.5 * (1 - x)) ** k


def _step(W, rho, x):
    """One time step for a batch: returns (rho_new, z[B, N_B]) with z_i = <Z_i>_t on B."""
    K = _einsum("pbak,wk->wpba", W, _input_amplitudes(x))                # K[w, a', b, a]
    KR = _einsum("wpba,wac->wpbc", K, rho)                               # K_b rho
    rho_new = _einsum("wpbc,wqbc->wpq", KR, K.conj())                    # sum_b K_b rho K_b^dagger
    prob_b = jnp.sum(KR.real * K.real + KR.imag * K.imag, axis=(1, 3))   # Tr[K_b rho K_b^dagger]
    return rho_new, _matmul(prob_b, z_signs(N_B).T)


def _step_vjp(W, rho, x, ct_rho_new, ct_z):
    """Transpose of `_step`; returns (ct_W, ct_rho[B, 64, 64], ct_x[B])."""
    c, pull_x = jax.vjp(_input_amplitudes, x)
    K = _einsum("pbak,wk->wpba", W, c)
    Kc = K.conj()
    G = 0.5 * (ct_rho_new + jnp.swapaxes(ct_rho_new, -1, -2).conj())
    ct_KR = _einsum("wpq,wqbc->wpbc", G, Kc) + _matmul(ct_z, z_signs(N_B))[:, None, :, None] * Kc
    ct_rho = _einsum("wpba,wpbc->wac", K, ct_KR)
    ct_K = 2 * _einsum("wpbc,wac->wpba", ct_KR, rho)
    ct_W = _einsum("wpba,wk->pbak", ct_K, c)
    (ct_x,) = pull_x(_einsum("wpba,pbak->wk", ct_K, W).real)
    return ct_W, ct_rho, ct_x


@jax.custom_vjp
def _recursion(W, rho0, x):
    """Recursion over the steps of windows x[B, T]; returns z[B, T, N_B] and rho[B, T, 64, 64]."""
    def body(rho, x_t):
        rho, z = _step(W, rho, x_t)
        return rho, (z, rho)
    _, (z, rhos) = jax.lax.scan(body, rho0, x.T)
    return jnp.swapaxes(z, 0, 1), jnp.swapaxes(rhos, 0, 1)


def _recursion_fwd(W, rho0, x):
    z, rhos = _recursion(W, rho0, x)
    return (z, rhos), (W, rho0, x, rhos)


def _recursion_bwd(residuals, cotangents):
    """Reverse sweep over the time steps with `_step_vjp`; the Kraus operators are rebuilt from W."""
    W, rho0, x, rhos = residuals
    ct_z, ct_rhos = cotangents
    rho_in = jnp.concatenate([rho0[:, None], rhos[:, :-1]], axis=1)      # state entering step t

    def body(carry, inputs):
        ct_rho, ct_W = carry
        rho, x_t, ct_z_t, ct_rho_t = inputs
        d_W, ct_rho, ct_x_t = _step_vjp(W, rho, x_t, ct_rho + ct_rho_t, ct_z_t)
        return (ct_rho, ct_W + d_W), ct_x_t

    per_step = (jnp.swapaxes(rho_in, 0, 1), x.T, jnp.swapaxes(ct_z, 0, 1), jnp.swapaxes(ct_rhos, 0, 1))
    (ct_rho0, ct_W), ct_x = jax.lax.scan(body, (jnp.zeros_like(rho0), jnp.zeros_like(W)), per_step, reverse=True)
    return ct_W, ct_rho0, ct_x.T


_recursion.defvjp(_recursion_fwd, _recursion_bwd)


def _rho0(W, batch):
    """rho^A_0 = |0..0><0..0| for every window of the batch."""
    return jnp.zeros((batch, W.shape[0], W.shape[0]), W.dtype).at[:, 0, 0].set(1.0)


@jax.jit
def _window_outputs(E, params, x_windows):
    """Outputs yhat[B, L] after every step of the windows x_windows[B, L]."""
    W = _isometry(E, params["angles"])
    batch, length = x_windows.shape
    chunk = min(batch, _CHUNK)
    chunks = jnp.pad(x_windows, ((0, -batch % chunk), (0, 0))).reshape(-1, chunk, length)
    z = jax.lax.map(lambda xs: _recursion(W, _rho0(W, chunk), xs)[0], chunks)
    return _matmul(z.reshape(-1, length, N_B)[:batch], params["readout"])


@jax.jit
def _final_probs(E, angles, x_windows):
    """B-outcome probabilities p[w, b] after the last step of each window."""
    W = _isometry(E, angles)
    rho = _rho0(W, x_windows.shape[0])

    def body(rho, x_t):
        rho, _ = _step(W, rho, x_t)
        return rho, None

    rho, _ = jax.lax.scan(body, rho, x_windows[:, :-1].T)
    K = _einsum("pbak,wk->wpba", W, _input_amplitudes(x_windows[:, -1]))
    KR = _einsum("wpba,wac->wpbc", K, rho)
    return jnp.sum(KR.real * K.real + KR.imag * K.imag, axis=(1, 3))


def final_probs(E, params, x):
    """Exact B-outcome distributions [W, 64] in float64, checked against the model output."""
    x = np.asarray(x, dtype=np.float32)
    p = np.concatenate([np.asarray(_final_probs(E, params["angles"], jnp.asarray(x[start:start + _CHUNK])), dtype=np.float64)
                        for start in range(0, x.shape[0], _CHUNK)])
    outputs = np.asarray(_window_outputs(E, params, jnp.asarray(x))[:, -1], dtype=np.float64)
    from_p = (p / p.sum(axis=1, keepdims=True)) @ z_signs(N_B).T @ np.asarray(params["readout"], dtype=np.float64)
    require(np.max(np.abs(from_p - outputs)) < 1e-4, "outcome distributions and model outputs disagree")
    return p


# --- 4. Training ---
def _quiet():
    """Silence the prints of the HQRNN scheduler classes (mode changes, new best losses)."""
    return contextlib.redirect_stdout(io.StringIO())


def make_optimizer(config):
    """Optimiser chain of hqrnn/trainers/autodiff.py; the caller scales the update by lr."""
    regularization = config.regularization_cfg
    return optax.chain(
        optax.clip_by_global_norm(regularization.clip_norm),
        optax.scale_by_adam(),
        optax.add_decayed_weights(regularization.weight_decay),
        optax.scale(-1.0),
    )


def window_loss(E, params, x, y):
    """Mean squared error of the output after the last step of the windows x[B, L] against y[B]."""
    return jnp.mean((_window_outputs(E, params, x)[:, -1] - y) ** 2)


def train(ds, seed, epochs=None, log=None):
    """Train on windows 0..159 with the HQRNN recipe; returns (best params, history, info)."""
    config = Config(model=1)
    if epochs is not None:
        config.training_cfg.max_epochs = int(epochs)
    epochs, batch_size = config.training_cfg.max_epochs, config.training_cfg.batch_size
    lr_min = float(config.training_cfg.learning_rate_min)
    require(config.scheduler_toggle_cfg.use_complex_scheduler, "Config(model=1) must use the FFF-mode scheduler")
    require(config.mode_cfg.flee_noise_sigma == 0.0, "flee noise is assumed to be switched off")
    with _quiet():
        scheduler, controller = Scheduler(config), ModeController(config)
    optimizer = make_optimizer(config)

    @jax.jit
    def train_step(E, params, opt_state, x, y, lr):
        """One optimiser step; returns the loss before the update."""
        value, grads = jax.value_and_grad(window_loss, argnums=1)(E, params, x, y)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, jax.tree_util.tree_map(lambda u: lr * u, updates))
        return params, opt_state, value

    E = entangler(seed)
    x, y = rate_to_sym(ds.X).astype(np.float32), rate_to_sym(ds.y).astype(np.float32)
    rng = np.random.default_rng(seed)
    params = init_params()
    opt_state = optimizer.init(params)
    best, history = None, []
    for epoch in range(epochs):
        batch = rng.choice(N_TRAIN, size=batch_size, replace=False)
        with _quiet():
            base_lr, _ = scheduler.get_lr(epoch, controller.state)
        lr = max(base_lr * controller.get_lr_multiplier(), lr_min)
        mode = controller.state.mode.value
        params, opt_state, loss = train_step(E, params, opt_state, x[batch], y[batch], lr)
        loss = float(loss)
        require(math.isfinite(loss), f"non-finite loss at epoch {epoch}")
        with _quiet():
            result = controller.update(loss, base_lr, epoch)
        history.append({"epoch": epoch, "lr": lr, "mode": mode, "loss": loss})
        if result.should_save_best:
            best = {"params": params, "epoch": epoch, "loss": loss}
        if log is not None and (epoch % 50 == 0 or epoch == epochs - 1):
            log(f"epoch {epoch:4d}  loss {loss:.6f}  lr {lr:.2e}  mode {mode}  best epoch {best['epoch'] if best else '-'}")
    require(best is not None, "the mode controller never reported a best loss")
    info = {"best_epoch": best["epoch"], "best_loss": best["loss"], "epochs": epochs, "batch_size": batch_size}
    return {key: np.asarray(value) for key, value in best["params"].items()}, history, info
