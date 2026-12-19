import pennylane as qml
import jax.numpy as jnp
from jax import random
from hqrnn.config.base import Config

# --- 1. Quantum model ---
# Reg.D = wires 0 to n_D-1, Reg.H = the rest; the amplitude of |d>_D |h>_H in qml.state() is at d * 2**n_H + h

class QuantumModel:
    def __init__(self, config: Config):
        self.config = config
        self.wires = list(range(config.model_cfg.n_qubits))
        self.dev = qml.device("default.qubit", wires=self.wires, shots=None)

        @qml.qnode(self.dev, interface="jax")
        def circuit_for_probs(params, h_state, x_row, label_idx, use_x: bool = True):
            self._circuit_content(params, h_state, x_row, label_idx, use_x)
            return qml.probs(wires=range(self.config.model_cfg.n_D))

        @qml.qnode(self.dev, interface="jax")
        def circuit_for_state(params, h_state, x_row, label_idx, use_x: bool = True):
            self._circuit_content(params, h_state, x_row, label_idx, use_x)
            return qml.state()

        self.circuit_for_probs = circuit_for_probs
        self.circuit_for_state = circuit_for_state


    # --- 2. Circuit ---

    def _circuit_content(self, params, h_state, x_row, label_idx, use_x):
        cfg = self.config.model_cfg
        qml.StatePrep(h_state, wires=range(cfg.n_D, cfg.n_qubits))
        for i in range(cfg.n_H):
            qml.RY(params["label_embed"][label_idx, i], wires=cfg.n_D + i)
        if use_x:  # False: Reg.D starts every step in |0...0>
            for i in range(cfg.n_D):
                qml.RY(jnp.pi * x_row[i], wires=i)
        self.ansatz(params, self.wires)


    # --- 3. Parameter initialization ---

    def initialize_params(self, key, n_classes=2):
        cfg = self.config.model_cfg
        keys = random.split(key, 5)
        theta_1q = random.normal(keys[0], (cfg.depth, cfg.n_qubits, 3)) * jnp.sqrt(2.0 / (cfg.n_qubits * 3))  # U3 angles
        theta_zzD = random.normal(keys[1], (cfg.depth, cfg.n_D)) * jnp.sqrt(2.0 / cfg.depth)  # R_zz on the data ring
        theta_zzH = random.normal(keys[2], (cfg.depth, cfg.n_H)) * jnp.sqrt(2.0 / cfg.depth)  # R_zz on the hidden ring
        theta_zzX = random.normal(keys[3], (min(cfg.n_D, cfg.n_H),)) * jnp.sqrt(2.0 / cfg.depth)  # R_zz across registers, shared by all layers
        label_embed = random.normal(keys[4], (n_classes, cfg.n_H)) * 0.1  # class label angles on Reg.H
        params = {
            "theta_1q": theta_1q, "theta_zzD": theta_zzD,
            "theta_zzH": theta_zzH, "theta_zzX": theta_zzX,
            "label_embed": label_embed
        }
        if cfg.use_final_u3_D:
            # final U3 layer on Reg.D, same scale as the ansatz U3 angles
            params["theta_1q_f"] = random.normal(random.fold_in(key, 5), (cfg.n_D, 3)) * jnp.sqrt(2.0 / (cfg.n_qubits * 3))
        return params

    @staticmethod
    def count_params(params) -> int:
        return int(sum(v.size for v in params.values()))


    # --- 4. Ansatz ---

    def ansatz(self, params, wires):
        cfg = self.config.model_cfg
        for d in range(cfg.depth):
            for i in range(cfg.n_qubits):
                qml.U3(params["theta_1q"][d, i, 0], params["theta_1q"][d, i, 1], params["theta_1q"][d, i, 2], wires=wires[i])
            for i in range(cfg.n_D):
                qml.IsingZZ(params["theta_zzD"][d, i], wires=[i, (i + 1) % cfg.n_D])
            for i in range(cfg.n_H):
                qml.IsingZZ(params["theta_zzH"][d, i], wires=[cfg.n_D + i, cfg.n_D + (i + 1) % cfg.n_H])
            for i in range(min(cfg.n_D, cfg.n_H)):
                qml.IsingZZ(params["theta_zzX"][i], wires=[i, cfg.n_D + i])
        if cfg.use_final_u3_D:
            for i in range(cfg.n_D):
                qml.U3(params["theta_1q_f"][i, 0], params["theta_1q_f"][i, 1], params["theta_1q_f"][i, 2], wires=wires[i])
        # parameters: 4*depth*n_qubits + min(n_D, n_H) + n_classes*n_H, plus 3*n_D with the final U3 layer


    # --- 5. Partial measurement of Reg.D ---

    def conditional_hidden(self, full_state, d_idx):
        """Unnormalized state of Reg.H after outcome d_idx of Reg.D, from the full statevector of one QRB."""
        cfg = self.config.model_cfg
        return jnp.reshape(full_state, (2 ** cfg.n_D, 2 ** cfg.n_H))[d_idx, :]


    # --- 6. Exact output probabilities (one QRB as a channel on Reg.H) ---

    @staticmethod
    def _u3(angles):
        """U3 matrices [..., 2, 2] from angles [..., 3] (PennyLane convention)."""
        theta, phi, delta = angles[..., 0], angles[..., 1], angles[..., 2]
        c, s = jnp.cos(theta / 2), jnp.sin(theta / 2)
        row0 = jnp.stack([c + 0j, -jnp.exp(1j * delta) * s], axis=-1)
        row1 = jnp.stack([jnp.exp(1j * phi) * s, jnp.exp(1j * (phi + delta)) * c], axis=-1)
        return jnp.stack([row0, row1], axis=-2)

    @staticmethod
    def _ry(angle):
        c, s = jnp.cos(angle / 2), jnp.sin(angle / 2)
        return jnp.stack([jnp.stack([c, -s], axis=-1), jnp.stack([s, c], axis=-1)], axis=-2) + 0j

    @staticmethod
    def _kron(mats):
        """Kronecker product of mats in order (wire 0 = most significant bit)."""
        out = mats[0]
        for m in mats[1:]:
            out = jnp.kron(out, m)
        return out

    def _zz_phases(self, params, layer):
        """R_zz phases P[d, h] of one layer for basis states d of Reg.D and h of Reg.H."""
        cfg = self.config.model_cfg
        zD = 1.0 - 2.0 * jnp.array([[(d >> (cfg.n_D - 1 - i)) & 1 for i in range(cfg.n_D)] for d in range(2 ** cfg.n_D)])
        zH = 1.0 - 2.0 * jnp.array([[(h >> (cfg.n_H - 1 - i)) & 1 for i in range(cfg.n_H)] for h in range(2 ** cfg.n_H)])
        phase_D = sum(params["theta_zzD"][layer, i] * zD[:, i] * zD[:, (i + 1) % cfg.n_D] for i in range(cfg.n_D))
        phase_H = sum(params["theta_zzH"][layer, i] * zH[:, i] * zH[:, (i + 1) % cfg.n_H] for i in range(cfg.n_H))
        phase_X = sum(params["theta_zzX"][i] * zD[:, i][:, None] * zH[:, i][None, :] for i in range(min(cfg.n_D, cfg.n_H)))
        return jnp.exp(-0.5j * (phase_D[:, None] + phase_H[None, :] + phase_X))

    def channel_operators(self, params, label_idx):
        """Operators of one QRB for every input basis state of Reg.D, used by `channel_step`."""
        cfg = self.config.model_cfg
        label = self._kron([self._ry(params["label_embed"][label_idx, j]) for j in range(cfg.n_H)])
        u3 = self._u3(params["theta_1q"])  # [depth, n_qubits, 2, 2]
        UD = [self._kron([u3[l, i] for i in range(cfg.n_D)]) for l in range(cfg.depth)]
        UH = [self._kron([u3[l, cfg.n_D + j] for j in range(cfg.n_H)]) for l in range(cfg.depth)]
        P = [self._zz_phases(params, l) for l in range(cfg.depth)]
        if cfg.use_final_u3_D:
            u3f = self._u3(params["theta_1q_f"])
            F = self._kron([u3f[i] for i in range(cfg.n_D)])
        else:
            F = jnp.eye(2 ** cfg.n_D, dtype=UD[0].dtype)
        B = UH[0] @ label
        if cfg.depth == 1:
            a = UD[0]  # a[d, x]
            G = jnp.einsum("dx,dh,dg->xhg", jnp.abs(a) ** 2, P[0], jnp.conj(P[0]))
            Z = jnp.einsum("de,eh,ex->xdh", F, P[0], a)
            return {"B": B, "G": G, "Q": jnp.abs(Z) ** 2}
        T = jnp.einsum("dx,dh,hk->xdhk", UD[0], P[0], B)  # T[x, d, h', h]
        for l in range(1, cfg.depth):
            T = jnp.einsum("de,xehk->xdhk", UD[l], T)
            T = jnp.einsum("hg,xdgk->xdhk", UH[l], T)
            T = P[l][None, :, :, None] * T
        T = jnp.einsum("de,xehk->xdhk", F, T)
        return {"T": T}

    def channel_step(self, ops, rho, x_idx):
        """One QRB on hidden state rho with input basis state x_idx; returns (probs, rho')."""
        if "T" in ops:
            Tx = ops["T"][x_idx]
            Trho = jnp.einsum("dhk,kl->dhl", Tx, rho)
            probs = jnp.real(jnp.sum(Trho * jnp.conj(Tx), axis=(1, 2)))
            return probs, jnp.einsum("dhl,dgl->hg", Trho, jnp.conj(Tx))
        sigma = ops["B"] @ rho @ jnp.conj(ops["B"]).T
        probs = ops["Q"][x_idx] @ jnp.real(jnp.diagonal(sigma))
        return probs, ops["G"][x_idx] * sigma

    def initial_hidden_density(self):
        n = 2 ** self.config.model_cfg.n_H
        return jnp.zeros((n, n), dtype=jnp.complex64).at[0, 0].set(1.0)
