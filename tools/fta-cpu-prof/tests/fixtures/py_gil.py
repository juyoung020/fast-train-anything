# GIL fixture: a spinning thread (holds the GIL), a sleeper (never holds it while sleeping) and,
# unless argv[2] == "noblock", a thread that blocks in native code WITHOUT releasing the GIL
# (ctypes.PyDLL keeps the GIL across the call). OS thread names are set for the profiler.
import ctypes, sys, threading, time

dur = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
block = not (len(sys.argv) > 2 and sys.argv[2] == "noblock")
k32 = ctypes.WinDLL("kernel32")
k32.GetCurrentThread.restype = ctypes.c_void_p
k32.SetThreadDescription.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
end = time.perf_counter() + dur

def name(n):
    k32.SetThreadDescription(k32.GetCurrentThread(), n)

def spin():
    name("py-spin")
    x = 0
    while time.perf_counter() < end:
        x += 1

def sleeper():
    name("py-sleeper")
    while time.perf_counter() < end:
        time.sleep(0.01)

def gil_blocker():
    name("py-gil-blocker")
    pk = ctypes.PyDLL("kernel32")
    while time.perf_counter() < end:
        pk.Sleep(20)  # GIL held for 20 ms while blocked
        time.sleep(0.005)

ts = [threading.Thread(target=f) for f in ([spin, sleeper] + ([gil_blocker] if block else []))]
for t in ts: t.start()
for t in ts: t.join()
