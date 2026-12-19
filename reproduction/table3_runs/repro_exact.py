"""Rerun the Table III HQRNN runs (Bitcoin ours1, S&P 500 ours2) with the code in this repository folder.

usage (from the repository folder that holds hqrnn/ and runs/):
    python repro_exact.py {bitcoin_ours1,snp500_ours2} [--csv url|local|PATH] [--full] [--out repro_exact]
"""
# --- 1. Settings ---
import argparse
import hashlib
import json
import os
import pickle
import shutil
import sys
import time
from dataclasses import fields, is_dataclass
from pathlib import Path

RUNS = {
    "bitcoin_ours1": dict(
        run_dir="runs/model/1/0122/lr_init/bitcoin_lrinit0.001_seed8/Q6D1_B64_hd29862d4",
        seed=8, hash="d29862d4", fight_end=675,
        target_md5="a5160844bb25a9a37719f527b2e63188",
        data_md5="5b7c2d202f47412b6e6a4ce4ceb946d4"),
    "snp500_ours2": dict(
        run_dir="runs/model/1/mmdexp3/exp11_Scheduler_MMD/use_complex_scheduler_True_seed_5/Q6D1_B64_hb35cfedd",
        seed=5, hash="b35cfedd", fight_end=795,
        target_md5="4a74dd6df6eb64a257580fad94cc28a4",
        data_md5="ed25132fd5541d7834fcdb12e8edce0b"),
}
LOCAL_CSV = {"bitcoin_ours1": "data/model_1_bitcoin.csv", "snp500_ours2": "data/model_1_snp.csv"}


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


class Stop(Exception):
    pass


# --- 2. Main ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", choices=sorted(RUNS))
    ap.add_argument("--csv", default="url", help="url: the URL stored in config.json; local: data/ copy; or a file path")
    ap.add_argument("--run-dir", default=None, help="original run folder (default: the path under runs/)")
    ap.add_argument("--out", default="repro_exact")
    ap.add_argument("--full", action="store_true", help="train all epochs instead of stopping at the target Fight end")
    ap.add_argument("--check", type=int, default=0, help="stop after this many epochs and compare their losses with the original")
    a = ap.parse_args()
    spec = RUNS[a.run]
    sys.path.insert(0, os.getcwd())

    import jax
    import numpy as np
    import pandas as pd
    print("jax", jax.__version__, "| jaxlib", jax.lib.__version__, "| numpy", np.__version__, "| devices", jax.devices())
    print("XLA_FLAGS =", os.environ.get("XLA_FLAGS", ""), "| JAX_PLATFORMS =", os.environ.get("JAX_PLATFORMS", ""))

    from hqrnn.config.base import Config, ExperimentConfig
    from hqrnn.utils.seed import set_seed

    run_dir = Path(a.run_dir or spec["run_dir"])
    saved = json.load(open(run_dir / "config.json"))

    # same order as the original scripts: seed first, then config, model, data, trainer
    set_seed(spec["seed"])
    cfg = Config(model=1)
    cfg.exp_cfg = ExperimentConfig(**saved["exp_cfg"])
    for sec, vals in saved.items():
        obj = getattr(cfg, sec, None)
        if is_dataclass(obj) and isinstance(vals, dict):
            names = {f.name for f in fields(obj)}
            for k, v in vals.items():
                if k in names:
                    setattr(obj, k, v)
    h = cfg.get_hash()
    print(f"{a.run}: seed {spec['seed']}, config hash {h} (original {spec['hash']})")
    if h != spec["hash"]:
        sys.exit("config hash differs from the original run; stopping")

    if a.csv == "local":
        cfg.dataset_cfg.csv_path = LOCAL_CSV[a.run]
    elif a.csv != "url":
        cfg.dataset_cfg.csv_path = a.csv
    src = cfg.dataset_cfg.csv_path
    tmp = Path(a.out) / f"{a.run}_input.csv"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    pd.read_csv(src).to_csv(tmp, index=False) if src.startswith("http") else shutil.copy(src, tmp)
    print(f"data: {src} | md5 of the table read {md5(tmp) if not src.startswith('http') else '(see below)'}")
    if src.startswith("http"):
        import urllib.request
        raw = urllib.request.urlopen(src).read()
        print(f"md5 of the downloaded file {hashlib.md5(raw).hexdigest()} (repository copy {spec['data_md5']})")
    cfg.checkpoint_cfg.base_checkpoint_dir = str(Path(a.out) / a.run)

    from hqrnn.quantum.model import QuantumModel
    from hqrnn.data_handler.snp import SnpDataHandler
    from hqrnn.visualizer.snp import SnpVisualizer
    from hqrnn.utils.checkpoint import CheckpointManager
    from hqrnn.trainers.autodiff import Trainer_Autodiff

    q = QuantumModel(config=cfg)
    dh = SnpDataHandler(config=cfg)
    vis = SnpVisualizer(config=cfg, q_model=q)
    vis.set_data_handler(dh)
    cm = CheckpointManager(config=cfg)
    tr = Trainer_Autodiff(cfg, q, dh, vis, cm)

    ########################################################################
    # Added: copy the checkpoint saved at every Fight end and stop at the target one.
    ########################################################################
    keep = Path(cm.exp_dir) / "fight_end_ckpt"
    keep.mkdir(parents=True, exist_ok=True)
    orig = vis.visualize_samples

    def hook(*args, **kw):
        r = orig(*args, **kw)
        tag = str(kw.get("tag", ""))
        if tag.startswith("fight_end_epoch_"):
            ep = int(tag.rsplit("_", 1)[1])
            for name in ("final.pkl", f"fightend{getattr(tr, 'fight_phase_count', 0)}.pkl"):
                p = Path(cm.ckpt_dir) / name
                if p.exists():
                    shutil.copy(p, keep / f"epoch_{ep}.pkl")
                    break
            print(f"Fight end at epoch {ep} (original {spec['fight_end']})")
            if ep >= spec["fight_end"] and not a.full:
                raise Stop
        return r
    vis.visualize_samples = hook

    if a.check:
        from hqrnn.scheduler.loss_history import LossHistory
        add = LossHistory.add

        def add_and_stop(self, epoch, d, *args, **kw):
            add(self, epoch, d, *args, **kw)
            if epoch + 1 >= a.check:
                ref = pickle.load(open(run_dir / "ckpt" / "final.pkl", "rb"))["loss_history"]["losses"]["total"]
                mine = self.losses["total"]
                for i in range(a.check):
                    print(f"  epoch {i}: rerun {mine[i]:.9f}  original {ref[i]:.9f}  diff {mine[i] - ref[i]:+.2e}")
                print("first epochs identical" if all(mine[i] == ref[i] for i in range(a.check)) else "first epochs differ")
                raise Stop
        LossHistory.add = add_and_stop

    t0 = time.time()
    try:
        tr.run()
    except Stop:
        pass
    print(f"training time {time.time() - t0:.0f} s")
    if a.check:
        return

    # --- 3. Comparison ---
    csvs = sorted(Path(cm.exp_dir).glob("csv/*fight_end_epoch_*.csv"))
    for f in csvs:
        m = md5(f)
        print(f"{f.name}: md5 {m} {'== target' if m == spec['target_md5'] else '!= target ' + spec['target_md5']}")
    ref = pickle.load(open(run_dir / "ckpt" / "final.pkl", "rb"))["loss_history"]["losses"]["total"]
    mine_files = sorted(keep.glob("epoch_*.pkl"), key=lambda p: int(p.stem.split("_")[1]))
    if mine_files:
        mine = pickle.load(open(mine_files[-1], "rb"))["loss_history"]["losses"]["total"]
        n = min(len(ref), len(mine))
        d = [abs(x - y) for x, y in zip(mine[:n], ref[:n])]
        first = next((i for i, x in enumerate(d) if x > 0), None)
        print(f"loss vs original over {n} epochs: identical up to epoch {first if first is not None else n}, max |diff| {max(d):.3g}")
        for i in range(min(10, n)):
            print(f"  epoch {i}: rerun {mine[i]:.9f}  original {ref[i]:.9f}  diff {mine[i] - ref[i]:+.2e}")


if __name__ == "__main__":
    main()
