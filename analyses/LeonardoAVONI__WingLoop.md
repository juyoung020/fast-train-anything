# LeonardoAVONI/WingLoop analysis (relevance: partial)
A tool that drives ASWING (flexible aircraft analysis) through subprocess stdin/stdout and connects it to Python/MATLAB/Simulink control in a closed loop. Commit `a518baf`. No speed claims.

## Techniques
1. **Co-simulation in blocks of K steps** (README "chunks of K timesteps"): reduces the number of round trips to the external process; the same trade-off as action repeat in training.
2. **End-of-file marker synchronization** `Aswing_Director.py::send_writefile_command_and_receive`: size stability alone gave truncated files under parallel load (actual occurrence recorded 2026-11-01).

## Anti-patterns
- Fixed `wait_time` busy-wait polling, `time.sleep(1e-8)` spinning, committed build artifacts.

## Sources
- https://github.com/LeonardoAVONI/WingLoop/blob/a518baff554958327f05a3b633f538789bea13fc/WingLoop_Library/Aswing_Director.py
- https://github.com/LeonardoAVONI/WingLoop/blob/a518baff554958327f05a3b633f538789bea13fc/README.md
