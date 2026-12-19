from .base import (
    DATA_DIR,
    ModelConfig,
    DatasetConfig,
    TrainingConfig,
    SchedulerConfig,
    ModeConfig,
    RegularizationConfig,
    CheckpointConfig,
)

# daily opening prices; evaluation covers the 200 days after the first seq_len + 1 rows
ASSETS = {
    "snp500": dict(
        start_year=2024, start_month=1, start_day=5,
        csv_path=str(DATA_DIR / "model_1_snp.csv"),
    ),
    "bitcoin": dict(
        start_year=2025, start_month=1, start_day=1,
        csv_path=str(DATA_DIR / "model_1_bitcoin.csv"),
    ),
}


def set_model1_params(config, asset="snp500"):
    if asset not in ASSETS:
        raise ValueError(f"Unknown asset: {asset}. Choose from {sorted(ASSETS)}.")
    # depth 1 uses the final U3 layer on Reg.D: 78 trainable parameters
    config.model_cfg = ModelConfig(depth=1, n_D=6, n_H=6, seq_len=10)
    config.dataset_cfg = DatasetConfig(
        total_days=200,
        resolution_exponent=10,  # nu: resolution 2**-10, range 31 * 2**-10
        **ASSETS[asset],
    )
    config.training_cfg = TrainingConfig(
        batch_size=64,
        max_epochs=1000,
        learning_rate_init=0.01,
        learning_rate_min=1e-6,
        plot_every_n_epochs=99999,
    )
    config.scheduler_cfg = SchedulerConfig(
        restart_period_epochs=20,
        restart_period_multiplier=2.0,
        restart_decay_rate=0.9,
        warmup_step_ratio=0.05,
        flee_warmup_bind=True,
        fight_end_use_warm_start=True,
    )
    config.mode_cfg = ModeConfig(
        fight_blocks_restart=True,
        fight_in_fight_threshold=0.5,
        fight_in_fight_window=40,
        fight_decay_rate=0.01,
        super_fight_lr_boost=0.5,
        protection_proportion=0.5,
        find_mode_sub_start=0.50,
        find_mode_sub_end=0.30,
        find_fight_rate=2.0,
        patience_num=100,
        cooldown_steps=10,
        stop_condition=10,
        ema_beta=0.90,
        flee_steps=0,
        flee_noise_sigma=0.0,
        volatility_window=50,
        volatility_threshold_start=0.40,
        volatility_threshold_end=0.30,
        volatility_patience=5,
    )
    config.regularization_cfg = RegularizationConfig(weight_decay=0.0, clip_norm=1e-6)
    config.checkpoint_cfg = CheckpointConfig(
        base_checkpoint_dir="runs/model/1" if asset == "snp500" else f"runs/model/1_{asset}",
        max_keep_checkpoints=5,
        allow_hash_mismatch=False,
    )
