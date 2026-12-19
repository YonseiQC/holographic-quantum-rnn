import json
import hashlib
from dataclasses import dataclass, asdict, field
from typing import Optional

# --- 1. Config dataclasses ---

@dataclass
class ModelConfig:
    depth: int  # ansatz depth
    n_D: int  # data register qubits
    n_H: int  # hidden register qubits
    seq_len: int  # time steps per sequence

    @property
    def n_qubits(self) -> int:
        return self.n_D + self.n_H


@dataclass
class DatasetConfig:
    csv_path: str
    # model 1: S&P 500
    total_days: Optional[int] = None
    map_exponent: Optional[int] = None  # bucket size 2**map_exponent over the 2**n_D values
    # models 1 and 2
    start_year: Optional[int] = None
    start_month: Optional[int] = None
    start_day: Optional[int] = None
    normalize_exponent: Optional[int] = None  # sets the representable rate range
    # model 2: power demand
    target_year: Optional[int] = None
    target_month: Optional[int] = None
    target_day: Optional[int] = None
    target_weekday: Optional[int] = None  # 0 = Monday, 6 = Sunday
    # model 3: digits
    first_digit: Optional[int] = None
    second_digit: Optional[int] = None


@dataclass
class TrainingConfig:
    batch_size: int
    max_epochs: int
    learning_rate_init: float  # first LR peak
    learning_rate_min: float  # LR lower bound
    plot_every_n_epochs: int  # used only with the simple scheduler


@dataclass
class SchedulerConfig:
    restart_period_epochs: int  # first restart period in find mode
    restart_period_multiplier: float  # period growth per restart
    restart_decay_rate: float  # peak LR decay per restart
    warmup_step_ratio: float  # warmup steps = fight length * ratio
    flee_warmup_bind: bool  # warmup steps equal flee steps
    fight_end_use_warm_start: bool  # linear warmup to the new peak after a fight


@dataclass
class LossConfig:
    mmd_sigma: float = 3.0  # RBF kernel width
    mmd_lambda: float = 0.45  # weight of the class-gap term
    mmd_k: float = 15.0  # smooth-max temperature over the two class losses


@dataclass
class ModeConfig:
    fight_blocks_restart: bool  # no restarts during fight
    fight_in_fight_threshold: float  # hit rate that starts super-fight
    fight_in_fight_window: int  # window for the super-fight hit rate
    fight_decay_rate: float  # exponential LR decay in fight
    super_fight_lr_boost: float  # LR multiplier in super-fight
    protection_proportion: float  # fraction of epochs with no mode changes
    find_mode_sub_start: float  # relative drop to enter fight, start
    find_mode_sub_end: float  # relative drop to enter fight, end
    find_fight_rate: float  # find LR / fight LR
    patience_num: int  # steps without improvement before flee
    cooldown_steps: int  # steps after a mode change
    stop_condition: int  # flee count that ends the search
    ema_beta: float  # loss EMA factor
    flee_steps: int  # used when flee_warmup_bind is False
    flee_noise_sigma: float  # parameter noise std during flee
    volatility_window: int  # window for the volatility check
    volatility_threshold_start: float  # CV threshold, start
    volatility_threshold_end: float  # CV threshold, end
    volatility_patience: int  # consecutive strikes before fight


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
    collapse_type: str  # "soft" or "hard"
    learning_mode: str  # "teacher_forcing" or "autoregressive"


@dataclass
class SchedulerToggleConfig:
    use_complex_scheduler: bool = True  # False: plain cosine decay


@dataclass
class Config:
    model: int = 1  # 1: S&P 500, 2: power demand, 3: digits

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
            set_model1_params(self)
        elif self.model == 2:
            from .model2 import set_model2_params
            set_model2_params(self)
        elif self.model == 3:
            from .model3 import set_model3_params
            set_model3_params(self)
        else:
            raise ValueError(f"Invalid model: {self.model}. Model must be 1, 2, or 3.")

    # --- 2. Hashing ---

    def to_dict(self):
        return asdict(self)

    def get_hash(self) -> str:
        d = self.to_dict()
        d.pop("model", None)

        if "training_cfg" in d:
            d["training_cfg"].pop("max_epochs", None)

        if "checkpoint_cfg" in d:
            d["checkpoint_cfg"].pop("base_checkpoint_dir", None)
            d["checkpoint_cfg"].pop("max_keep_checkpoints", None)
            d["checkpoint_cfg"].pop("allow_hash_mismatch", None)

        if "mode_cfg" in d:
            d["mode_cfg"].pop("protection_proportion", None)

        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]
