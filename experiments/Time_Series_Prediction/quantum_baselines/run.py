"""Train and evaluate one quantum time-series baseline (QRC or vQRNN) for one asset and seed.

usage: python run.py --model {qrc,vqrnn} --asset {bitcoin,snp500} [--seed 42] [--shots 1 10 100 1000 inf]
"""
# --- 1. Imports ---
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import common
import qrc

METRICS = ("return_pct", "sharpe", "mdd_pct", "rmse_pctpt", "da_pct", "ic")


# --- 2. Models ---
def trained_qrc(ds, seed, out):
    """Return (probs [200, 4096], signs [78, 4096], readout weights [78], bits)."""
    trained = qrc.train(ds, seed)
    np.savez(out / "checkpoint.npz", w=trained["w"], seed=seed)
    return trained["probs"], qrc.signs(), trained["w"], common.N_QUBITS


def trained_vqrnn(ds, seed, out, checkpoint):
    """Return (B-register probs [200, 64], signs [6, 64], readout weights [6], bits)."""
    import vqrnn          # needs JAX and the hqrnn package

    if checkpoint is None:
        params, history, info = vqrnn.train(ds, seed, log=lambda line: print(line, flush=True))
        np.savez(out / "checkpoint.npz", **params, seed=seed, best_epoch=info["best_epoch"], best_loss=info["best_loss"])
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(f"best checkpoint: epoch {info['best_epoch']}, mini-batch loss {info['best_loss']:.6f}", flush=True)
    else:
        with np.load(checkpoint) as stored:
            params = {"angles": stored["angles"], "readout": stored["readout"]}
            common.require("seed" not in stored or int(stored["seed"]) == seed,
                           "the checkpoint was trained with another seed (the seed fixes the entangler)")
        common.require(params["angles"].shape == (vqrnn.DEPTH, common.N_QUBITS, 3) and params["readout"].shape == (vqrnn.N_B,),
                       "the checkpoint does not hold the 72 angles and 6 readout weights of the vQRNN")
    x = common.rate_to_sym(ds.X)
    probs = vqrnn.final_probs(vqrnn.entangler(seed), params, x)
    return probs, common.z_signs(vqrnn.N_B), np.asarray(params["readout"], dtype=np.float64), vqrnn.N_B


# --- 3. Main ---
def main(argv=None):
    parser = argparse.ArgumentParser(description="QRC / vQRNN time-series baselines: train and evaluate.")
    parser.add_argument("--model", required=True, choices=sorted(common.MODEL_CODE))
    parser.add_argument("--asset", required=True, choices=sorted(common.ASSETS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shots", nargs="+", default=["1", "10", "100", "1000", "inf"],
                        help="shots per prediction day; inf = exact expectation values")
    parser.add_argument("--csv", default=None, help="local price CSV (columns Date, Open) instead of the data URL")
    parser.add_argument("--checkpoint", default=None, help="vQRNN only: evaluate this checkpoint.npz instead of training")
    parser.add_argument("--out", default=None, help="output directory (default results/<model>/<asset>/seed<seed>/)")
    args = parser.parse_args(argv)
    if args.checkpoint is not None and args.model != "vqrnn":
        parser.error("--checkpoint is for the vQRNN; the QRC readout is one least-squares fit")
    shot_counts = [None if s == "inf" else int(s) for s in args.shots]
    if any(n is not None and n < 1 for n in shot_counts):
        parser.error("--shots takes positive integers or inf")
    out = Path(args.out) if args.out else Path("results") / args.model / args.asset / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    ds = common.load_dataset(args.asset, args.csv)
    if args.model == "qrc":
        probs, signs, w, n_bits = trained_qrc(ds, args.seed, out)
    else:
        probs, signs, w, n_bits = trained_vqrnn(ds, args.seed, out, args.checkpoint)
    common.require(probs.shape == (common.N_DAYS, 2 ** n_bits), f"outcome distributions of shape {probs.shape}")
    probs = common.normalise(probs)
    print(f"{args.model} {args.asset} seed {args.seed}: model ready after {time.perf_counter() - t0:.0f} s", flush=True)

    rows = []
    for shots in shot_counts:
        label = "inf" if shots is None else str(shots)
        rng = None if shots is None else common.shot_rng(args.model, args.asset, args.seed, shots)
        rates, raw, outcomes = common.predict(probs, signs, w, shots, rng)
        frame = common.day_frame(ds, rates, raw, outcomes, n_bits)
        frame.to_csv(out / f"pred_n{label}.csv", index=False)
        rows.append({"model": args.model, "asset": args.asset, "seed": args.seed, "shots": label,
                     **common.evaluate(rates, ds.eval_prices), "n_clipped": int(frame["clipped"].sum())})
    rows.append({"model": "buy_and_hold", "asset": args.asset, "seed": "", "shots": "",
                 **common.buy_and_hold(ds.eval_prices)})
    table = pd.DataFrame(rows).reindex(columns=["model", "asset", "seed", "shots", *METRICS, "n_clipped"])
    table.to_csv(out / "metrics.csv", index=False)
    print(table.to_string(index=False, na_rep="", float_format=lambda v: f"{v:.3f}"))
    print(f"written to {out}/")


if __name__ == "__main__":
    main()
