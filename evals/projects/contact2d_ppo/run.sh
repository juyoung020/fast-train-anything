#!/usr/bin/env sh
# Reference training run (CPU, numpy). Extra args pass through, e.g. ./run.sh --seed 1 --log-csv run.csv
cd "$(dirname "$0")" && exec python train.py "$@"
