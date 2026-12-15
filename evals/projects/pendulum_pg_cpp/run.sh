#!/usr/bin/env sh
cd "$(dirname "$0")" && cmake -S . -B build -G Ninja >/dev/null && cmake --build build >/dev/null && exec ./build/pendulum_pg "$@"
