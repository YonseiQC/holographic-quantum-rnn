from enum import Enum
from dataclasses import dataclass
from collections import deque
from hqrnn.config.base import Config

# --- 1. Find-fight-flee mode state ---

class Mode(Enum):
    FIND = "find"  # wide search
    FIGHT = "fight"  # refine around the current best
    FLEE = "flee"  # move to a new search region


@dataclass
class UnifiedModeState:
    config: Config
    mode: Mode = Mode.FIND

    best_loss: float = float('inf')
    last_loss: float = float('inf')
    ema_loss: float = float('inf')
    no_improve: int = 0  # steps without improvement in fight
    cooldown: int = 0  # steps before the next mode change

    flee_left: int = 0
    fight_count: int = 0
    flee_count: int = 0

    finished: bool = False

    fight_entry_lr: float = 0.0
    volatility_strikes: int = 0  # consecutive volatility triggers in find

    is_super_fight: bool = False
    super_fight_entry_epoch: int = -1
    super_fight_duration: int = 0

    cycle_warmup_steps_hint: int = 0
    fight_start_epoch: int = -1
    fight_end_epoch: int = -1
    last_restart_warm_start: bool = False

    def __post_init__(self):
        self.recent_losses = deque(maxlen=self.config.mode_cfg.volatility_window)  # window for the volatility check
        self.fight_best_hits = deque(maxlen=self.config.mode_cfg.fight_in_fight_window)  # improvement history in fight


@dataclass
class ModeUpdateResult:
    mode_changed: bool = False
    should_save_best: bool = False
    should_generate_flee_samples: bool = False
    triggered_by_volatility: bool = False
    request_warm_start_after_fight: bool = False
    flee_bound_to_warmup: bool = False