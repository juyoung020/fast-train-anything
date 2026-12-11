#!/usr/bin/env sh
# Reference training run (C++, CPU). Builds once, then runs; extra args pass through, e.g. ./run.sh --seed 1 --log-csv run.csv
cd "$(dirname "$0")" && cmake -S . -B build -G Ninja >/dev/null && cmake --build build >/dev/null && exec ./build/pendulum_pg "$@"
