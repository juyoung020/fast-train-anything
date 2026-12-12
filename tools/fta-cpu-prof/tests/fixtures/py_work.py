# Benchmark fixture (not shipped): fixed amount of pure-Python work on the main thread plus a
# thread that sleeps in short slices; prints the work's elapsed seconds.
# With FTA_FIXTURE_GATE set, the timed work starts after one line on stdin.
import os, sys, threading, time

def hot_python_function(n):
    s = 0
    for i in range(n):
        s += (i * i) % 7
    return s

def outer_step(reps):
    for _ in range(reps):
        hot_python_function(20000)

def sleeper(done):
    while not done.is_set():
        time.sleep(0.005)

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    if os.environ.get("FTA_FIXTURE_GATE"):
        sys.stdin.readline()
    done = threading.Event()
    t = threading.Thread(target=sleeper, args=(done,), name="py-sleeper")
    t.start()
    t0 = time.perf_counter()
    outer_step(reps)
    el = time.perf_counter() - t0
    done.set()
    t.join()
    print(f"{el:.6f}", flush=True)
