#!/usr/bin/env sh
# Reference run (C++, CPU, JSBSim 1.3.0 F-16 x N). Builds once, then runs; extra args pass through.
cd "$(dirname "$0")" && cmake -S . -B build -G Ninja >/dev/null && cmake --build build --target f16_multi >/dev/null && exec ./build/f16_multi "$@"
