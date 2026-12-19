#!/usr/bin/env bash
# Retrain the two Table III HQRNN runs on one GPU and compare the predictions with the published files.
# usage: bash reproduction/table3_runs/repro_exact.sh [GPU_ID]
set -e
GPU=${1:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
PYTHON=${PYTHON:-python3}
VENV_SNP=${VENV_SNP:-$ROOT/venv_pre1111}
if [ -z "$VENV_BTC" ]; then
  if [ -x "$PWD/venv/bin/python" ]; then VENV_BTC=$PWD/venv; else VENV_BTC=$ROOT/venv_btc; fi
fi
OUT=$HERE/results
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=$GPU
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# --- 1. Environments ---
make_venv() {  # dir, requirements file, date for --exclude-newer
  if [ ! -x "$1/bin/python" ]; then
    "$PYTHON" -m venv "$1"
    "$1/bin/pip" install -q uv
    VIRTUAL_ENV="$1" "$1/bin/uv" pip install --exclude-newer "$3" -r "$2"
  fi
}
make_venv "$VENV_BTC" "$HERE/requirements_bitcoin.txt" 2026-01-22
make_venv "$VENV_SNP" "$HERE/requirements_snp500.txt" 2025-11-07

# --- 2. Runs (original package in reproduction/legacy) ---
cd "$ROOT/reproduction/legacy"
XLA_FLAGS="--xla_gpu_deterministic_ops=true" "$VENV_BTC/bin/python" "$HERE/repro_exact.py" bitcoin_ours1 \
  --run-dir "$HERE/bitcoin_ours1_run" --csv "$ROOT/data/model_1_bitcoin.csv" --out "$OUT" 2>&1 | tee "$OUT/bitcoin_ours1.log"
"$VENV_SNP/bin/python" "$HERE/repro_exact.py" snp500_ours2 \
  --run-dir "$HERE/snp500_ours2_run" --csv "$ROOT/data/model_1_snp.csv" --out "$OUT" 2>&1 | tee "$OUT/snp500_ours2.log"

# --- 3. Summary ---
grep -h "config hash\|md5 of the table\|fight_end_epoch_675\|fight_end_epoch_795" "$OUT"/*.log
