# CPU-only fixture for fta-prof end-to-end tests (no CUDA). Pure-Python hot loop + lock contention.
import sys, threading, time

lock = threading.Lock()
stop = time.time() + float(sys.argv[1] if len(sys.argv) > 1 else 3)

def compute_reward(n):
    s = 0.0
    for i in range(n):
        s += (i * 0.5) % 7
    return s

def contender():
    while time.time() < stop:
        with lock:
            compute_reward(20000)

ts = [threading.Thread(target=contender) for _ in range(3)]
for t in ts: t.start()
while time.time() < stop:
    compute_reward(50000)
for t in ts: t.join()
