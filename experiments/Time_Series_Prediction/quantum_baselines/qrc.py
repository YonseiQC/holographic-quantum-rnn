"""Quantum reservoir computing (QRC) baseline: 12 qubits, 78 readout weights, exact numpy simulation."""
# --- 1. Imports and constants ---
from __future__ import annotations

import numpy as np

from common import N_PARAMS, N_QUBITS, N_TRAIN, rate_to_sym, rate_to_unit, require, z_signs

J_S = 1.0                  # coupling scale, unit of energy and time
H_FIELD = 10.0 * J_S
DT = 10.0 / J_S


# --- 2. Reservoir ---
def couplings(seed, n=N_QUBITS):
    """Upper-triangular (n, n) couplings J_ij ~ U[-J_s/2, J_s/2] drawn from the seed."""
    J = np.zeros((n, n))
    J[np.triu_indices(n, 1)] = np.random.default_rng(seed).uniform(-0.5 * J_S, 0.5 * J_S, size=n * (n - 1) // 2)
    return J


def hamiltonian(J, h=H_FIELD):
    """Dense H = (h/2) sum_i Z_i + sum_{i<j} J_ij X_i X_j."""
    n = J.shape[0]
    idx = np.arange(2 ** n)
    ham = np.diag(0.5 * h * z_signs(n).sum(axis=0))
    for i, j in zip(*np.triu_indices(n, 1)):
        flip = (1 << (n - 1 - i)) | (1 << (n - 1 - j))      # X_i X_j flips bits i and j
        ham[idx, idx ^ flip] += J[i, j]
    return ham


def unitary(H, dt=DT):
    """U = exp(-i H dt) from the eigendecomposition of H."""
    energies, vectors = np.linalg.eigh(H)
    return (vectors * np.exp(-1j * energies * dt)) @ vectors.conj().T


# --- 3. Simulation ---
def signs(n=N_QUBITS):
    """Read-out observable signs [78, 4096]: Z_i, then Z_i Z_j for i < j."""
    z = z_signs(n)
    i, j = np.triu_indices(n, 1)
    return np.vstack([z, z[i] * z[j]])


def window_probs(s_windows, seed, n=N_QUBITS):
    """Exact z-basis outcome distributions [W, 2**n] after the last input of each window."""
    s_windows = np.asarray(s_windows, dtype=float)
    require(s_windows.ndim == 2 and 0 < s_windows.shape[1] <= n, "windows of 1..n inputs expected")
    require(bool(np.all((s_windows >= 0.0) & (s_windows <= 1.0))), "inputs must lie in [0, 1]")
    U = unitary(hamiltonian(couplings(seed, n)))
    d = U.shape[0] // 2
    u0, u1 = np.ascontiguousarray(U[:, :d]), np.ascontiguousarray(U[:, d:])      # input qubit in |0> / |1>
    del U
    rows = []
    for window in s_windows:
        xi = np.zeros((d, 1), dtype=complex)
        xi[0, 0] = 1.0                                                           # qubits 1..n-1 in |0..0>
        for s in window:
            phi = np.sqrt(1.0 - s) * (u0 @ xi) + np.sqrt(s) * (u1 @ xi)          # K xi, (2D, columns)
            xi = np.hstack((phi[:d], phi[d:]))                                   # factor of Tr_0[phi phi^dagger]
        rows.append((phi.real ** 2 + phi.imag ** 2).sum(axis=1))                 # diag(K sigma K^dagger)
    return np.array(rows)


# --- 4. Training ---
def train(ds, seed):
    """Exact outcome distributions and least-squares readout fitted on training windows 0..159."""
    probs = window_probs(rate_to_unit(ds.X), seed)
    require(bool(np.all(np.isfinite(probs))) and np.max(np.abs(probs.sum(axis=1) - 1.0)) < 1e-9,
            "the outcome probabilities do not sum to 1")
    features = probs @ signs().T                         # [200, 78]
    target = rate_to_sym(ds.y)
    w = np.linalg.lstsq(features[:N_TRAIN], target[:N_TRAIN], rcond=None)[0]
    require(w.size == N_PARAMS, f"{w.size} readout weights instead of {N_PARAMS}")
    return {"w": w, "probs": probs}
