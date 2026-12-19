"""Retrain one legacy digit checkpoint with the settings stored in it.

Usage: python retrain_legacy.py HQRNN  (or noGapMatching / noMMD / noFFF / noAdaptiveWeighting)
"""
import os
import sys
import pickle
from dataclasses import fields, is_dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # legacy hqrnn package

from hqrnn.config.base import Config, ExperimentConfig  # noqa: E402
from hqrnn.quantum.model import QuantumModel  # noqa: E402
from hqrnn.data_handler.digits import DigitDataHandler  # noqa: E402
from hqrnn.visualizer.digits import DigitVisualizer  # noqa: E402
from hqrnn.utils.checkpoint import CheckpointManager  # noqa: E402
from hqrnn.trainers.autodiff import Trainer_Autodiff  # noqa: E402

CKPTS = {
    "HQRNN": HERE / "checkpoints" / "HQRNN.pkl",
    **{n: HERE / "checkpoints" / "ablation" / f"{n}.pkl"
       for n in ["noGapMatching", "noMMD", "noFFF", "noAdaptiveWeighting"]},
}


def config_from_checkpoint(name: str) -> Config:
    with open(CKPTS[name], "rb") as f:
        saved = pickle.load(f)["config"]
    cfg = Config(model=3)
    cfg.exp_cfg = ExperimentConfig(**saved["exp_cfg"])
    for section, values in saved.items():
        obj = getattr(cfg, section, None)
        if not is_dataclass(obj) or not isinstance(values, dict):
            continue
        names = {fl.name for fl in fields(obj)}
        for k, v in values.items():
            if k in names:
                setattr(obj, k, v)
    cfg.dataset_cfg.csv_path = str(HERE.parents[2] / "data" / "model_3_digit.csv")
    cfg.checkpoint_cfg.base_checkpoint_dir = str(HERE / "retrain_runs" / name)
    ########################################################################
    # HQRNN_MAX_EPOCHS=N shortens the run (smoke test only).
    ########################################################################
    if os.environ.get("HQRNN_MAX_EPOCHS"):
        cfg.training_cfg.max_epochs = int(os.environ["HQRNN_MAX_EPOCHS"])
    return cfg


def main(name: str = "HQRNN"):
    cfg = config_from_checkpoint(name)
    print(f"[{name}] model_cfg={cfg.model_cfg}  exp_cfg={cfg.exp_cfg}")
    print(f"[{name}] loss_cfg={cfg.loss_cfg}  max_epochs={cfg.training_cfg.max_epochs}")
    q_model = QuantumModel(config=cfg)
    data_handler = DigitDataHandler(config=cfg)
    visualizer = DigitVisualizer(config=cfg, q_model=q_model)
    ckpt_manager = CheckpointManager(config=cfg)
    trainer = Trainer_Autodiff(cfg, q_model, data_handler, visualizer, ckpt_manager)
    return trainer.run()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "HQRNN")
