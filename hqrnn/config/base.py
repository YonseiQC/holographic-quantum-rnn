# --- 1. Imports and paths ---

import json
import hashlib
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

# CSV files shipped with the repository (from github.com/w-jiwonchoi/HQRNN_dataset)
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# --- 2. Component configs ---

@dataclass
class ModelConfig:
    depth: int  # ansatz depth
    n_D: int  # qubits in the data register
    n_H: int  # qubits in the hidden register
    seq_len: int  # time steps per sequence
    final_u3_D: Optional[bool] = None  # final U3 layer on Reg.D; None = depth 1 only

    @property
    def n_qubits(self) -> int:
        return self.n_D + self.n_H

    @property
    def use_final_u3_D(self) -> bool:
        # depth 1 would end on the diagonal R_zz layer, leaving Reg.D statistics independent of Reg.H
        return (self.depth == 1) if self.final_u3_D is None else bool(self.final_u3_D)


@dataclass
class DatasetConfig:
    csv_path: str
    # model 1
    total_days: Optional[int] = None
    map_exponent: Optional[int] = None  # bucket size 2**map_exponent over the 2**n_D labels
    # models 1 and 2
    start_year: Optional[int] = None
    start_month: Optional[int] = None
    start_day: Optional[int] = None
    resolution_exponent: Optional[int] = None  # nu: resolution 2**-nu
    # model 2
    target_year: Optional[int] = None
    target_month: Optional[int] = None
    target_day: Optional[int] = None
    target_weekday: Optional[int] = None  # 0 = Monday, 6 = Sunday
    # model 3
    first_digit: Optional[int] = None
    second_digit: Optional[int] = None


@dataclass
class TrainingConfig:
    batch_size: int
    max_epochs: int
    learning_rate_init: float  # first LR peak
    learning_rate_min: float  # LR lower bound
    plot_every_n_epochs: int  # plot interval without the complex scheduler


@dataclass
class SchedulerConfig:
    restart_period_epochs: int  # restart period in find mode (epochs)
    restart_period_multiplier: float  # next period = period * multiplier
    restart_decay_rate: float  # next peak LR = peak LR * decay_rate
    warmup_step_ratio: float  # warmup steps = fight length * ratio
    flee_warmup_bind: bool  # True: flee steps equal warmup steps
    fight_end_use_warm_start: bool  # True: linear warm-up to the new peak after fight


@dataclass
class LossConfig:
    mmd_sigma: float = 3.0  # RBF kernel sigma
    mmd_lambda: float = 0.5  # gap-matching weight lambda
    mmd_k: float = 15.0  # LogSumExp temperature k
    adaptive_weighting: bool = True  # False: plain mean (L0 + L1) / 2


def combine_class_losses(L0, L1, loss_cfg):
    """Adaptive class weighting: (1/k) log(exp(k L0) + exp(k L1)), or the mean when disabled."""
    import jax
    import jax.numpy as jnp
    k = float(loss_cfg.mmd_k)
    if not loss_cfg.adaptive_weighting or k <= 0.0:
        return 0.5 * (L0 + L1)
    return jax.nn.logsumexp(k * jnp.stack([L0, L1])) / k


@dataclass
class ModeConfig:
    fight_blocks_restart: bool  # no restarts during fight
    fight_in_fight_threshold: float  # hit rate to enter super-fight
    fight_in_fight_window: int  # window for the super-fight hit rate
    fight_decay_rate: float  # exponential LR decay rate in fight
    super_fight_lr_boost: float  # LR multiplier in super-fight
    protection_proportion: float  # fraction of epochs with no mode changes
    find_mode_sub_start: float  # initial relative-drop threshold for fight
    find_mode_sub_end: float  # final relative-drop threshold
    find_fight_rate: float  # find LR / fight LR
    patience_num: int  # steps without improvement before flee
    cooldown_steps: int  # cooldown after a mode change
    stop_condition: int  # flee events before stopping
    ema_beta: float  # loss EMA factor
    flee_steps: int  # flee length when not bound to warmup
    flee_noise_sigma: float  # parameter noise std during flee
    volatility_window: int  # window for the loss CV
    volatility_threshold_start: float  # initial CV threshold
    volatility_threshold_end: float  # final CV threshold
    volatility_patience: int  # consecutive strikes before trigger


@dataclass
class RegularizationConfig:
    weight_decay: float
    clip_norm: float


@dataclass
class CheckpointConfig:
    base_checkpoint_dir: str
    max_keep_checkpoints: int
    allow_hash_mismatch: bool


@dataclass
class ExperimentConfig:
    loss_function: str  # "nll" or "mmd"
    collapse_type: str  # "exact", "soft" or "hard"
    learning_mode: str  # "teacher_forcing" or "autoregressive"


@dataclass
class SchedulerToggleConfig:
    use_complex_scheduler: bool = True  # False: cosine annealing without restarts


# --- 3. Top-level config ---

@dataclass
class Config:
    model: int = 1  # 1: S&P 500 / Bitcoin, 2: power demand, 3: digit generation
    asset: str = "snp500"  # model 1 only: "snp500" or "bitcoin"

    model_cfg: ModelConfig = field(init=False)
    dataset_cfg: DatasetConfig = field(init=False)
    training_cfg: TrainingConfig = field(init=False)
    scheduler_cfg: SchedulerConfig = field(init=False)
    scheduler_toggle_cfg: SchedulerToggleConfig = field(default_factory=SchedulerToggleConfig)
    mode_cfg: ModeConfig = field(init=False)
    regularization_cfg: RegularizationConfig = field(init=False)
    checkpoint_cfg: CheckpointConfig = field(init=False)
    loss_cfg: LossConfig = field(default_factory=LossConfig)
    exp_cfg: ExperimentConfig = field(init=False)

    def __post_init__(self):
        if self.model == 1:
            from .model1 import set_model1_params
            set_model1_params(self, asset=self.asset)
        elif self.model == 2:
            from .model2 import set_model2_params
            set_model2_params(self)
        elif self.model == 3:
            from .model3 import set_model3_params
            set_model3_params(self)
        else:
            raise ValueError(f"Invalid model: {self.model}. Model must be 1, 2, or 3.")

    # --- 4. Hashing ---

    def to_dict(self):
        return asdict(self)

    def get_hash(self) -> str:
        d = self.to_dict()
        d.pop("model", None)
        d.pop("asset", None)

        if "training_cfg" in d:
            d["training_cfg"].pop("max_epochs", None)

        if "checkpoint_cfg" in d:
            d["checkpoint_cfg"].pop("base_checkpoint_dir", None)
            d["checkpoint_cfg"].pop("max_keep_checkpoints", None)
            d["checkpoint_cfg"].pop("allow_hash_mismatch", None)

        if "mode_cfg" in d:
            d["mode_cfg"].pop("protection_proportion", None)

        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]
