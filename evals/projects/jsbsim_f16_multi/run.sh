#!/usr/bin/env sh
cd "$(dirname "$0")" && cmake -S . -B build -G Ninja >/dev/null && cmake --build build --target f16_multi >/dev/null && exec ./build/f16_multi "$@"
