# Dev helper (not shipped, Windows x64): re-derive the CPython 3.10–3.12 struct offsets that
# src/pyframes.rs `static_offsets` hard-codes, by searching this interpreter's own memory for
# known pointers/values. Run it with the target interpreter and compare with the table.
# Reads go through ReadProcessMemory (a foreign call: no Python frame is pushed while reading,
# and wild pointers cannot crash the probe).
import ctypes, struct, sys, threading, time

P = ctypes.c_void_p
api = ctypes.pythonapi
api.PyInterpreterState_Get.restype = P
api.PyThreadState_Get.restype = P
k32 = ctypes.windll.kernel32
k32.GetCurrentProcess.restype = P
k32.ReadProcessMemory.argtypes = [P, P, P, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
HP = k32.GetCurrentProcess()
BUF = ctypes.create_string_buffer(4096)
N = ctypes.c_size_t(0)

def raw(addr, n):
    if not k32.ReadProcessMemory(HP, addr, BUF, n, ctypes.byref(N)): return None
    return BUF.raw[:n]

def find_q(base, val, n, step=8):
    b = raw(base, n)
    return [o for o in range(0, n - 7, step) if struct.unpack_from("<Q", b, o)[0] == val] if b else []

v = sys.version_info[:2]
rt = ctypes.addressof(ctypes.c_char.in_dll(api, "_PyRuntime"))
interp, ts = api.PyInterpreterState_Get(), api.PyThreadState_Get()
out = {"version": sys.version.split()[0]}
out["rt.interpreters_head"] = find_q(rt, interp, 2048)[:1]
out["ts.interp"] = find_q(ts, interp, 400)[:1]
b = raw(ts, 512)
out["ts.thread_id(u32)"] = [o for o in range(0, 512, 4) if struct.unpack_from("<I", b, o)[0] == threading.get_native_id()][:1]
ev, box = threading.Event(), {}
def other():
    box["ts"] = api.PyThreadState_Get(); ev.set(); time.sleep(0.3)
th = threading.Thread(target=other); th.start(); ev.wait()
out["is.threads_head"] = find_q(interp, box["ts"], 4096)[:1]
out["ts.next"] = find_q(box["ts"], ts, 400)[:1]
th.join()

def callee():
    me = sys._getframe()
    # read inline (no helper call), so the thread's current frame is this one
    k32.ReadProcessMemory(HP, ts, BUF, 512, ctypes.byref(N))
    tsb = BUF.raw[:512]
    if v == (3, 10):
        return {"ts.frame": [o for o in range(0, 505, 8) if struct.unpack_from("<Q", tsb, o)[0] == id(me)],
                "fr.f_back": find_q(id(me), id(me.f_back), 128), "fr.f_code": find_q(id(me), id(me.f_code), 128)}
    mi = struct.unpack_from("<Q", ctypes.string_at(id(me) + 24, 8))[0]          # PyFrameObject.f_frame
    ci = struct.unpack_from("<Q", ctypes.string_at(id(me.f_back) + 24, 8))[0]
    cf = []
    for o in range(0, 505, 8):
        p = struct.unpack_from("<Q", tsb, o)[0]
        if p > 0x10000 and k32.ReadProcessMemory(HP, p, BUF, 16, ctypes.byref(N)):
            r = BUF.raw[:16]
            cf += [(o, k) for k in (0, 8) if struct.unpack_from("<Q", r, k)[0] == mi]
    return {"ts.cframe(+current_frame)": cf, "fr.previous": find_q(mi, ci, 80), "fr.f_code": find_q(mi, id(me.f_code), 80)}
def caller(): return callee()
out.update(caller())

class C:
    def meth(self): pass
code = C.meth.__code__
for name in ["co_filename", "co_name"] + (["co_qualname"] if v >= (3, 11) else []) + ["co_linetable"]:
    out["co." + name] = find_q(id(code), id(getattr(code, name)), 256)[:1]
cb = raw(id(code), 256)
out["co.firstlineno"] = [o for o in range(0, 256, 4) if struct.unpack_from("<i", cb, o)[0] == code.co_firstlineno][:1]
out["str ascii header"] = sys.getsizeof("") - 1
out["str compact header"] = sys.getsizeof("Ā") - 4
print(out)

# GIL state: (locked int == 1, last_holder == this tstate) while this thread runs Python.
def gil_probe():
    hits = []
    def scan_gil(base, n, tag):
        b = raw(base, n)
        if not b: return
        for o in range(0, n - 7, 8):
            if struct.unpack_from("<Q", b, o)[0] == ts:
                for k in range(o + 4, min(o + 24, n - 3), 4):
                    if struct.unpack_from("<i", b, k)[0] == 1:
                        hits.append((tag, o, k - o))
    if v >= (3, 12):
        ib = raw(interp, 4096)
        for o in range(0, 4089, 8):
            p = struct.unpack_from("<Q", ib, o)[0]
            if p > 0x10000 and raw(p, 8):
                b = raw(p, 64)
                if b and struct.unpack_from("<Q", b, 8)[0] == ts and struct.unpack_from("<i", b, 16)[0] == 1:
                    hits.append(("interp->gil ptr", o, "last_holder@8 locked@16"))
    else:
        scan_gil(rt, 2048, "_PyRuntime")
    return hits
out2 = {"gil": gil_probe()}
print(out2)
