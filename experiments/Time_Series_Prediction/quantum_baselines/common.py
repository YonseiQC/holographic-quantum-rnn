"""Shared data, encoding, shot sampling and metrics for the QRC and vQRNN baselines."""
# --- 1. Constants ---
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

S = 31.0 / 1024.0                    # (2**(n_D-1) - 1) * 2**-nu, n_D = 6, nu = 10
SEQ_LEN = 10                         # L_seq: rates per window
N_DAYS = 200                         # evaluation days, Day 1 .. Day 200
N_TRAIN = 160                        # windows 0..159 (Day 1..160) are the training windows
N_PRICES = N_DAYS + SEQ_LEN + 1      # 211 opening prices
N_QUBITS = 12
N_PARAMS = 78

EPS = 1e-9                           # neutral band of the trading rule, relative to y_{t-1}
ANNUAL_DAYS = 252                    # annualisation of the Sharpe ratio (both assets)
TIE_TOL = 1e-9                       # rates (percentage points) closer than this count as equal

# price files (columns Date, Open); day0 / day200 are checked after loading
DATA_URL = str(Path(__file__).resolve().parents[3] / "data") + "/"  # in-repo copies
ASSETS = {
    "snp500": {"csv": "model_1_snp.csv", "start": "2024-01-05",
               "day0": ("2024-01-22", 4853.42), "day200": ("2024-11-05", 5722.43)},
    "bitcoin": {"csv": "model_1_bitcoin.csv", "start": "2025-01-01",
                "day0": ("2025-01-11", 94700.8359375), "day200": ("2025-07-30", 117921.9921875)},
}
MODEL_CODE = {"qrc": 1, "vqrnn": 2}          # part of the shot seed
ASSET_CODE = {"snp500": 1, "bitcoin": 2}


def require(condition, message):
    """Check that survives `python -O`."""
    if not condition:
        raise AssertionError(message)


# --- 2. Data ---
class Dataset(NamedTuple):
    asset: str
    X: np.ndarray             # [200, 10] window i = rates r[i..i+9]
    y: np.ndarray             # [200]     target of window i = r[i+10] = rate of Day i+1
    eval_prices: np.ndarray   # [201]     opening prices of Day 0 .. Day 200
    eval_dates: np.ndarray    # [201]     datetime64[D]


def load_dataset(asset, csv=None):
    """Load the 200 windows of one asset from the in-repo data or a local CSV."""
    require(asset in ASSETS, f"unknown asset {asset!r}; choose from {sorted(ASSETS)}")
    spec = ASSETS[asset]
    frame = pd.read_csv(DATA_URL + spec["csv"] if csv is None else csv, float_precision="round_trip")
    require(list(frame.columns) == ["Date", "Open"], f"{asset}: columns Date, Open expected")
    require(not frame.isna().any().any(), f"{asset}: NaN in the price file")
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame = frame.sort_values("Date").reset_index(drop=True)
    frame = frame[frame["Date"] >= pd.Timestamp(spec["start"])].head(N_PRICES)
    require(len(frame) == N_PRICES, f"{asset}: {len(frame)} rows from {spec['start']}, need {N_PRICES}")

    dates = np.array(frame["Date"].to_numpy(), dtype="datetime64[D]")
    prices = np.array(frame["Open"].to_numpy(), dtype=np.float64)
    require(bool(np.all(np.diff(dates) > np.timedelta64(0, "D"))), f"{asset}: dates must be strictly increasing")
    require(bool(np.all(np.isfinite(prices)) and np.all(prices > 0.0)), f"{asset}: prices must be finite and positive")
    rates = prices[1:] / prices[:-1] - 1.0
    ds = Dataset(asset=asset,
                 X=np.stack([rates[i:i + SEQ_LEN] for i in range(N_DAYS)]),
                 y=rates[SEQ_LEN:].copy(),
                 eval_prices=prices[SEQ_LEN:].copy(),
                 eval_dates=dates[SEQ_LEN:].copy())
    for name, day in (("day0", 0), ("day200", N_DAYS)):
        date, price = spec[name]
        require(ds.eval_dates[day] == np.datetime64(date), f"{asset}: Day {day} is {ds.eval_dates[day]}, not {date}")
        require(ds.eval_prices[day] == price, f"{asset}: Day {day} price is {ds.eval_prices[day]!r}, not {price!r}")
    return ds


# --- 3. Encoding ---
def clip_rate(r):
    """clip(r, -S, S): the representable range of the HQRNN encoding."""
    return np.clip(np.asarray(r, dtype=np.float64), -S, S)


def rate_to_unit(r):
    """QRC input s = (clip(r) + S) / (2S) in [0, 1]."""
    return (clip_rate(r) + S) / (2.0 * S)


def rate_to_sym(r):
    """x = clip(r) / (2S) in [-1/2, 1/2]: the vQRNN input and the training target of both readouts."""
    return clip_rate(r) / (2.0 * S)


def decode(y):
    """Decode y into (raw rate 2S*y, rate clipped to [-S, S])."""
    raw = 2.0 * S * np.asarray(y, dtype=np.float64)
    return raw, np.clip(raw, -S, S)


# --- 4. Shots ---
def z_signs(n):
    """Signs [n, 2**n] of Z_i on basis states; qubit 0 is the most significant bit."""
    return 1.0 - 2.0 * ((np.arange(2 ** n)[None, :] >> (n - 1 - np.arange(n))[:, None]) & 1)


def shot_rng(model, asset, seed, shots):
    """Shot stream default_rng([seed, shots, model code, asset code])."""
    return np.random.default_rng([int(seed), int(shots), MODEL_CODE[model], ASSET_CODE[asset]])


def normalise(p):
    """Clip negative rounding and renormalise distributions [..., K] in float64."""
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, None)
    return p / p.sum(axis=-1, keepdims=True)


def sample_outcomes(p, n, rng):
    """Draw n outcomes per day [T, n] from p [T, K] by inverse CDF."""
    cdf = np.cumsum(p, axis=1)
    u = rng.random((p.shape[0], n)) * cdf[:, -1:]
    out = np.empty((p.shape[0], n), dtype=np.int32)
    for t in range(p.shape[0]):
        out[t] = np.minimum(np.searchsorted(cdf[t], u[t], side="right"), p.shape[1] - 1)
    return out


def empirical(outcomes, k):
    """Outcome frequencies [T, K] of the recorded shots [T, n]."""
    t, n = outcomes.shape
    counts = np.zeros((t, k))
    np.add.at(counts, (np.repeat(np.arange(t), n), outcomes.ravel()), 1.0)
    return counts / n


def predict(p, signs, w, shots, rng=None):
    """Return (pred_rate, raw_rate, outcomes); shots=None uses exact expectation values."""
    outcomes = None if shots is None else sample_outcomes(p, shots, rng)
    freq = p if shots is None else empirical(outcomes, p.shape[1])
    raw, rate = decode((freq @ signs.T) @ w)
    return rate, raw, outcomes


# --- 5. Metrics ---
def _vector(values, length, name):
    array = np.asarray(values, dtype=np.float64)
    require(array.shape == (length,) and bool(np.all(np.isfinite(array))), f"{name}: need {length} finite values")
    return array


def compound(pred_rates, eval_prices):
    """Predicted prices compounded from the Day-0 price, never re-anchored."""
    return _vector(eval_prices, N_DAYS + 1, "eval_prices")[0] * np.cumprod(1.0 + _vector(pred_rates, N_DAYS, "pred_rates"))


def daily_series(pred_prices, eval_prices):
    """Per-day actual and predicted rates (percent) and position (1 after buy, 0 after sell)."""
    y = _vector(eval_prices, N_DAYS + 1, "eval_prices")
    yhat = _vector(pred_prices, N_DAYS, "pred_prices")
    prev = y[:-1]
    r_act = (y[1:] - prev) / prev * 100.0
    r_hat = (yhat - prev) / prev * 100.0
    buy = yhat > prev * (1.0 + EPS)
    sell = yhat < prev * (1.0 - EPS)
    pos = np.empty(N_DAYS, dtype=np.int64)
    held = 0
    for t in range(N_DAYS):
        if buy[t]:
            held = 1
        elif sell[t]:
            held = 0
        pos[t] = held
    return r_act, r_hat, pos


def _strategy_stats(r_act, pos):
    """Total return, Sharpe ratio and maximum drawdown of the hold-asset / hold-cash strategy."""
    r = pos * r_act / 100.0
    wealth = np.cumprod(1.0 + r)
    spread = r.std(ddof=1)
    peak = np.maximum.accumulate(wealth)
    return {
        "return_pct": float((wealth[-1] - 1.0) * 100.0),
        "sharpe": float(r.mean() * np.sqrt(ANNUAL_DAYS) / spread) if spread > 0.0 else 0.0,
        "mdd_pct": float(np.max(1.0 - wealth / peak) * 100.0),
    }


def _varies(values):
    """False if all values are equal within TIE_TOL."""
    return bool(np.any(np.diff(np.sort(values)) > TIE_TOL))


def _pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float(np.clip(a @ b / np.sqrt((a @ a) * (b @ b)), -1.0, 1.0))


def evaluate(pred_rates, eval_prices):
    """Return, Sharpe, MDD, RMSE, DA and IC over the 200 days."""
    r_act, r_hat, pos = daily_series(compound(pred_rates, eval_prices), eval_prices)
    correct = np.sign(r_hat) == np.sign(r_act)
    return {
        **_strategy_stats(r_act, pos),
        "rmse_pctpt": float(np.sqrt(np.mean((r_hat - r_act) ** 2))),
        "da_pct": float(100.0 * correct.sum() / correct.size),
        "ic": _pearson(r_hat, r_act) if _varies(r_hat) and _varies(r_act) else 0.0,
    }


def buy_and_hold(eval_prices):
    """Return, Sharpe ratio and maximum drawdown of a position held on all 200 days."""
    y = _vector(eval_prices, N_DAYS + 1, "eval_prices")
    return _strategy_stats((y[1:] - y[:-1]) / y[:-1] * 100.0, np.ones(N_DAYS, dtype=np.int64))


def day_frame(ds, pred_rates, raw_rates, outcomes=None, n_bits=0):
    """One row per evaluation day; single-shot runs also get the measured bitstring."""
    pred_prices = compound(pred_rates, ds.eval_prices)
    frame = pd.DataFrame({
        "day": np.arange(1, N_DAYS + 1),
        "date": ds.eval_dates[1:].astype(str),
        "split": np.where(np.arange(N_DAYS) < N_TRAIN, "train", "test"),
        "actual_price": ds.eval_prices[1:],
        "prev_actual_price": ds.eval_prices[:-1],
        "actual_rate": ds.y,
        "pred_rate": pred_rates,
        "pred_rate_raw": raw_rates,
        "clipped": np.abs(raw_rates) > S,
        "pred_price": pred_prices,
        "position": daily_series(pred_prices, ds.eval_prices)[2],
    })
    if outcomes is not None and outcomes.shape[1] == 1:
        frame["bitstring"] = [format(int(b), f"0{n_bits}b") for b in outcomes[:, 0]]
    return frame
