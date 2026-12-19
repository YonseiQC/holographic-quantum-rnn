import pennylane as qml
import jax.numpy as jnp
from jax import random
from hqrnn.config.base import Config

# --- 1. Quantum model ---

class QuantumModel:
    def __init__(self, config: Config):
        self.config = config
        self.wires = list(range(config.model_cfg.n_qubits))
        self.dev = qml.device("default.qubit", wires=self.wires, shots=None)  # analytic probabilities


        @qml.qnode(self.dev, interface="jax")
        def circuit_for_probs(params, h_state, x_row, label_idx, use_x: bool = True):
            self._circuit_content(params, h_state, x_row, label_idx, use_x)
            return qml.probs(wires=range(self.config.model_cfg.n_D))  # data register only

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
            qml.RZ(params["label_embed"][label_idx, i], wires=cfg.n_D + i)  # label embedding on hidden qubits
        if use_x:
            for i in range(cfg.n_D):
                qml.RY(jnp.pi * x_row[i], wires=i)
        self.ansatz(params, self.wires)


    # --- 3. Parameters ---

    def initialize_params(self, key, n_classes=2):
        cfg = self.config.model_cfg
        keys = random.split(key, 5)
        theta_1q = random.normal(keys[0], (cfg.depth, cfg.n_qubits, 3)) * jnp.sqrt(2.0 / (cfg.n_qubits * 3))
        theta_zzD = random.normal(keys[1], (cfg.depth, cfg.n_D)) * jnp.sqrt(2.0 / cfg.depth)
        theta_zzH = random.normal(keys[2], (cfg.depth, cfg.n_H)) * jnp.sqrt(2.0 / cfg.depth)
        theta_zzX = random.normal(keys[3], (min(cfg.n_D, cfg.n_H),)) * jnp.sqrt(2.0 / cfg.depth)
        label_embed = random.normal(keys[4], (n_classes, cfg.n_H)) * 0.1
        return {
            "theta_1q": theta_1q, "theta_zzD": theta_zzD,
            "theta_zzH": theta_zzH, "theta_zzX": theta_zzX,
            "label_embed": label_embed
        }


    # --- 4. Ansatz ---

    def ansatz(self, params, wires):
        cfg = self.config.model_cfg
        for d in range(cfg.depth):
            for i in range(cfg.n_qubits):
                qml.U3(params["theta_1q"][d, i, 0], params["theta_1q"][d, i, 1], params["theta_1q"][d, i, 2], wires=wires[i])
            for i in range(cfg.n_D):
                qml.IsingZZ(params["theta_zzD"][d, i], wires=[i, (i + 1) % cfg.n_D])  # data ring
            for i in range(cfg.n_H):
                qml.IsingZZ(params["theta_zzH"][d, i], wires=[cfg.n_D + i, cfg.n_D + (i + 1) % cfg.n_H])  # hidden ring
            for i in range(min(cfg.n_D, cfg.n_H)):
                qml.IsingZZ(params["theta_zzX"][i], wires=[i, cfg.n_D + i])  # data-hidden coupling
