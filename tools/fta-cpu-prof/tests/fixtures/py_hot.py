# Fixture target (not shipped): a Python program with one hot function, a sleeping thread
# and a lock-contended pair, for fta-cpu-prof tests.
import sys, threading, time

def hot_python_function(n):
    s = 0
    for i in range(n):
        s += (i * i) % 7
    return s

def outer_step(deadline):
    while time.time() < deadline:
        hot_python_function(20000)

def sleeper(deadline):
    while time.time() < deadline:
        time.sleep(0.02)

if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    deadline = time.time() + secs
    t = threading.Thread(target=sleeper, args=(deadline,), name="py-sleeper")
    t.start()
    outer_step(deadline)
    t.join()
