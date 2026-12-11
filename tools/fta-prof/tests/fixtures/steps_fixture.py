"""Step-file fixture for fta-prof B1 tests.
usage: steps_fixture.py <steps_file> <steady|jitter> <step_ms> <total_s> [<hold_file> <hold_after_s>]
Appends one `<perf_counter seconds>` line per step; creates <hold_file> after <hold_after_s> seconds."""
import sys, time

steps, mode, step_ms, total = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
hold, hold_after = (sys.argv[5], float(sys.argv[6])) if len(sys.argv) > 6 else (None, 0.0)
t0 = time.perf_counter()
i = 0
with open(steps, "a", buffering=1) as f:
    while time.perf_counter() - t0 < total:
        d = step_ms if mode == "steady" else step_ms * (1 if i % 2 else 4) * (1 + (i % 7) / 3)
        end = time.perf_counter() + d / 1000.0
        while time.perf_counter() < end:  # busy step: sleep granularity on Windows is ~15 ms
            pass
        f.write(f"{time.perf_counter():.6f}\n")
        i += 1
        if hold and time.perf_counter() - t0 >= hold_after:
            open(hold, "w").close()
            hold = None
