// tfa_rec.cpp - recorder runtime for C/C++ references (`tfa baseline` on a native entry).
//
// Linked into both builds that harness/native_rec/tfa_record.cmake makes of the user's sources:
//   record build (-O0 -g -finstrument-functions): every user function entry/exit reaches
//     tfa_enter_impl / tfa_exit_impl (via tfa_rec_stubs.S) with the function's CFA. The plan file,
//     computed by `tfa` from the binary's DWARF, says which functions are step functions and where
//     each boundary tensor lives (frame slot -> deref -> member offsets -> array / std::vector).
//   speed build (user's optimisation flags, -fpatchable-function-entry=5,0): only the driver's entry
//     is patched with `call tfa_tramp`; every driver call appends one line to the steps file.
// Without TFA_REC_MODE in the environment the runtime does nothing.
//
// Environment (set by tfa):
//   TFA_REC_MODE      discover | record | speed
//   TFA_REC_PLAN      plan file (discover, record)
//   TFA_REC_META      meta json written at the end (discover, record)
//   TFA_REC_TRUTH     truth safetensors (record)          TFA_REC_RNG_OUT  rng safetensors (record)
//   TFA_REC_K         driver calls to record (record)     TFA_REC_DONE     file written when finished
//   TFA_REC_INJECT    rng safetensors whose draws replace the live draws
//   TFA_REC_LOWP_FROM truth safetensors: each recorded call starts from its recorded inputs rounded to
//                     low precision (TFA_REC_LOWP = auto | f32 | bf16 | f16); outputs rounded the same way
//   TFA_REC_PERTURB_ULP  move the float inputs of the plan's `P` function by N f32 ulp at its first
//                     call inside the driver
//   TFA_REC_DISCOVER_S  discover mode: stop after this many seconds (default 20)
//   TFA_REC_STEPS     steps file (speed)                  TFA_REC_DRIVER_RVA  hex RVA of the driver (speed)
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
extern "C" char __executable_start;
#endif

#define NI __attribute__((no_instrument_function))

extern "C" void tfa_tramp();  // tfa_rec_stubs.S
extern "C" {
typedef void (*tfa_emit_fn)(void* ctx, const char* name, double v);
typedef void (*tfa_roots_fn)(void* obj, tfa_emit_fn emit, void* ctx);
}

namespace {

enum DT { F64, F32, F16, I64, I32, I16, I8, U64, U32, U16, U8, BOOL };
const char* DT_ST[] = {"F64", "F32", "F16", "I64", "I32", "I16", "I8", "U64", "U32", "U16", "U8", "BOOL"};
const char* DT_SPEC[] = {"f64", "f32", "f16", "i64", "i32", "i16", "i8", "u64", "u32", "u16", "u8", "bool"};
const int DT_SZ[] = {8, 4, 2, 8, 4, 2, 1, 8, 4, 2, 1, 1};

NI int dt_parse(const char* s) {
    for (int i = 0; i < 12; i++)
        if (!strcmp(s, DT_SPEC[i])) return i;
    return -1;
}

struct Op { bool deref; int64_t add; };
struct Leaf {
    std::string name;
    std::string kind;  // term N: named-root adapter ("jsbsim")
    int io = 3;        // 1 in, 2 out, 3 both
    bool writable = true;
    int dt = F64;
    char term = 'A';   // A fixed array, V std::vector, S scalar, N named roots (adapter reads the object by name)
    std::vector<int64_t> dims;
    int64_t root = 0;
    std::vector<Op> ops;
};
struct Fn {
    uint64_t rva = 0;
    std::string name;
    int cfa_reg = 7;
    int64_t cfa_off = 0;
    bool rec = false;
    std::vector<Leaf> leaves;
    uint64_t calls = 0, calls_recorded = 0, bytes = 0, pre = 0;
    bool capped = false;
    std::vector<std::vector<int64_t>> shape;  // per leaf, first recorded call
    std::vector<char> shape_set;
};

struct Tensor { std::string name; int dt; std::vector<int64_t> shape; size_t off, len; };
struct Store {
    std::vector<char> data;
    std::vector<Tensor> idx;
    NI void add(const std::string& n, int dt, const std::vector<int64_t>& sh, const void* p, size_t len) {
        size_t o = data.size();
        data.resize(o + len);
        if (len) memcpy(data.data() + o, p, len);
        idx.push_back({n, dt, sh, o, len});
    }
    NI bool write(const std::string& path, const std::map<std::string, std::string>& meta) const {
        std::string h = "{";
        size_t off = 0;
        bool first = true;
        if (!meta.empty()) {
            h += "\"__metadata__\":{";
            bool f2 = true;
            for (auto& kv : meta) { h += (f2 ? "" : ",") + std::string("\"") + kv.first + "\":\"" + kv.second + "\""; f2 = false; }
            h += "}";
            first = false;
        }
        for (auto& t : idx) {
            h += first ? "" : ",";
            first = false;
            h += "\"" + t.name + "\":{\"dtype\":\"" + DT_ST[t.dt] + "\",\"shape\":[";
            for (size_t i = 0; i < t.shape.size(); i++) h += (i ? "," : "") + std::to_string(t.shape[i]);
            h += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.len) + "]}";
            off += t.len;
        }
        h += "}";
        while (h.size() % 8) h += ' ';
        std::string tmp = path + ".tmp";
        FILE* f = fopen(tmp.c_str(), "wb");
        if (!f) return false;
        uint64_t hl = h.size();
        fwrite(&hl, 8, 1, f);
        fwrite(h.data(), 1, h.size(), f);
        for (auto& t : idx) fwrite(data.data() + t.off, 1, t.len, f);
        fclose(f);
        remove(path.c_str());
        return rename(tmp.c_str(), path.c_str()) == 0;
    }
};

// ---- minimal safetensors reader (inject / lowp)
struct StRead {
    std::vector<char> buf;
    size_t base = 0;
    struct E { int dt; std::vector<int64_t> shape; size_t a, b; };
    std::unordered_map<std::string, E> m;
    NI bool load(const char* path) {
        FILE* f = fopen(path, "rb");
        if (!f) return false;
        fseek(f, 0, SEEK_END);
        long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        buf.resize(n);
        if (fread(buf.data(), 1, n, f) != (size_t)n) { fclose(f); return false; }
        fclose(f);
        uint64_t hl;
        memcpy(&hl, buf.data(), 8);
        std::string h(buf.data() + 8, hl);
        base = 8 + hl;
        // parse {"name":{"dtype":"F64","shape":[..],"data_offsets":[a,b]},...}
        size_t i = 0;
        while ((i = h.find('"', i)) != std::string::npos) {
            size_t j = h.find('"', i + 1);
            std::string key = h.substr(i + 1, j - i - 1);
            size_t ob = h.find('{', j);
            size_t cb = h.find('}', ob);
            std::string body = h.substr(ob, cb - ob);
            i = cb + 1;
            if (key == "__metadata__") continue;
            E e;
            size_t d = body.find("\"dtype\":\"");
            std::string dts = body.substr(d + 9, body.find('"', d + 9) - d - 9);
            e.dt = 0;
            for (int t = 0; t < 12; t++) if (dts == DT_ST[t]) e.dt = t;
            size_t s = body.find("\"shape\":[") + 9;
            size_t se = body.find(']', s);
            std::string sh = body.substr(s, se - s);
            for (char* p = &sh[0]; *p;) { if (*p >= '0' && *p <= '9') { e.shape.push_back(strtoll(p, &p, 10)); } else p++; }
            size_t o = body.find("\"data_offsets\":[") + 16;
            e.a = strtoull(body.c_str() + o, nullptr, 10);
            e.b = strtoull(body.c_str() + body.find(',', o) + 1, nullptr, 10);
            m[key] = e;
        }
        return true;
    }
    NI const E* get(const std::string& n) const { auto it = m.find(n); return it == m.end() ? nullptr : &it->second; }
    NI const char* ptr(const E* e) const { return buf.data() + base + e->a; }
};

// ---- low precision
NI float bf16_round(float x) {
    if (std::isnan(x)) return x;
    uint32_t u;
    memcpy(&u, &x, 4);
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000u;
    memcpy(&x, &u, 4);
    return x;
}
NI float f16_round(float x) {  // round to the nearest binary16 value (kept in a float)
    if (!std::isfinite(x) || x == 0) return x;
    int e;
    std::frexp(x, &e);
    int sh = e - 11;
    if (sh < -24) sh = -24;  // subnormals
    return (float)(std::nearbyint(std::ldexp((double)x, -sh)) * std::ldexp(1.0, sh));
}
// level: 0 none, 1 f32, 2 bf16, 3 f16
NI void round_buf(void* p, int dt, size_t n, int level) {
    if (!level) return;
    if (dt == F64) {
        double* d = (double*)p;
        for (size_t i = 0; i < n; i++) {
            float f = (float)d[i];
            if (level == 2) f = bf16_round(f);
            if (level == 3) f = f16_round(f);
            if (std::isfinite(f) || !std::isfinite(d[i])) d[i] = f;  // out of the low format's range: kept
        }
    } else if (dt == F32) {
        float* d = (float*)p;
        for (size_t i = 0; i < n; i++) d[i] = level == 2 ? bf16_round(d[i]) : level == 3 ? f16_round(d[i]) : d[i];
    }
}

// ---- named roots: adapters register per kind (static initializers, before init())
NI std::map<std::string, tfa_roots_fn>& roots_reg() { static std::map<std::string, tfa_roots_fn> m; return m; }
// one layout per (function, leaf): element i is always the same name; names first seen later are appended,
// names absent from a call are NaN; finish() pads every recorded vector to the final length
struct RootLayout { std::unordered_map<std::string, size_t> idx; std::vector<std::string> names; };
struct RootsOut { std::vector<double> v; RootLayout* lay; };
NI void roots_emit(void* ctx, const char* name, double v) {
    RootsOut* o = (RootsOut*)ctx;
    auto it = o->lay->idx.find(name);
    size_t i;
    if (it == o->lay->idx.end()) { i = o->lay->names.size(); o->lay->idx.emplace(name, i); o->lay->names.push_back(name); }
    else i = it->second;
    if (o->v.size() <= i) o->v.resize(o->lay->names.size(), NAN);
    o->v[i] = v;
}

// ---- state
struct Frame { int fn; char* cfa; uint64_t call; bool rec; };
struct RngKey { int caller; int kind; bool operator<(const RngKey& o) const { return caller != o.caller ? caller < o.caller : kind < o.kind; } };
struct RngSite { uint64_t calls = 0, draws = 0; std::map<uint64_t, std::vector<uint64_t>> per_call; uint64_t last_call = ~0ull; };
const char* RNG_KIND[] = {"rand", "minstd_rand0", "minstd_rand", "mt19937", "mt19937_64"};
const int RNG_DT[] = {I32, U32, U32, U32, U64};

struct Rt {
    int mode = 0;  // 0 off, 1 discover, 2 record, 3 speed
    bool ready = false, finished = false;
    uintptr_t base = 0;
    std::vector<Fn> fns;
    std::unordered_map<uintptr_t, int> by_addr;
    int driver = -1, perturb_fn = -1;
    uint64_t k = 0, driver_calls = 0;
    std::vector<Frame> stack;
    Store truth;
    std::map<RngKey, RngSite> rng;
    StRead inject;
    bool injecting = false;
    std::unordered_map<std::string, size_t> inject_pos;
    uint64_t inject_hits = 0, inject_miss = 0;
    std::string inject_first_miss;
    StRead lowp_src;
    bool lowp = false;
    int lowp_kind = 0;  // 0 auto, 1 f32, 2 bf16, 3 f16
    int perturb_ulp = 0;
    bool perturbed = false;
    std::map<std::pair<int, int>, uint64_t> edges;
    std::map<std::string, RootLayout> root_names;  // "<fn>/<leaf>" -> element names
    std::vector<std::pair<size_t, std::string>> root_tensors;  // truth index -> layout key
    std::vector<int> first_order;
    std::vector<char> seen;
    double t0 = 0, discover_s = 20;
    uint64_t tick = 0;
    size_t max_bytes_fn = 64ull << 20, max_bytes = 3ull << 30;
    std::string meta_path, truth_path, rng_path, done_path, note;
    double record_s = 0;
    // speed
    FILE* steps = nullptr;
    uint64_t steps_n = 0;
    bool in_rt = false;  // reentrancy guard
};
Rt* R = nullptr;

NI double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

NI uintptr_t image_base() {
#if defined(_WIN32)
    return (uintptr_t)GetModuleHandleW(nullptr);
#else
    return (uintptr_t)&__executable_start;
#endif
}

NI bool load_plan(Rt& r, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    static char line[1 << 16];
    while (fgets(line, sizeof line, f)) {
        size_t L = strlen(line);
        while (L && (line[L - 1] == '\n' || line[L - 1] == '\r')) line[--L] = 0;
        char* p = line;
        if (p[0] == 'D' && p[1] == ' ') {
            uint64_t rva = strtoull(p + 2, nullptr, 16);
            for (size_t i = 0; i < r.fns.size(); i++) if (r.fns[i].rva == rva) r.driver = (int)i;
            r.note += "";
            // driver may precede its F line; resolve after
            if (r.driver < 0) r.driver = -(int)(rva & 0x7fffffff) - 2;
        } else if (p[0] == 'P' && p[1] == ' ') {
            uint64_t rva = strtoull(p + 2, nullptr, 16);
            for (size_t i = 0; i < r.fns.size(); i++) if (r.fns[i].rva == rva) r.perturb_fn = (int)i;
        } else if (p[0] == 'F' && p[1] == ' ') {
            Fn fn;
            char* q;
            fn.rva = strtoull(p + 2, &q, 16);
            fn.cfa_reg = (int)strtol(q, &q, 10);
            fn.cfa_off = strtoll(q, &q, 10);
            fn.rec = strtol(q, &q, 10) != 0;
            while (*q == ' ') q++;
            fn.name = q;
            r.fns.push_back(fn);
        } else if (p[0] == 'L' && p[1] == ' ' && !r.fns.empty()) {
            Leaf lf;
            char* q = p + 2;
            lf.io = (int)strtol(q, &q, 10);
            lf.writable = strtol(q, &q, 10) != 0;
            while (*q == ' ') q++;
            char dts[8] = {0};
            int n = 0;
            while (*q && *q != ' ' && n < 7) dts[n++] = *q++;
            lf.dt = dt_parse(dts);
            int nd = (int)strtol(q, &q, 10);
            for (int i = 0; i < nd; i++) lf.dims.push_back(strtoll(q, &q, 10));
            while (*q == ' ') q++;
            lf.term = *q++;
            lf.root = strtoll(q, &q, 10);
            int nops = (int)strtol(q, &q, 10);
            for (int i = 0; i < nops; i++) {
                while (*q == ' ') q++;
                if (*q == 'D') { lf.ops.push_back({true, 0}); q++; }
                else lf.ops.push_back({false, strtoll(q, &q, 10)});
            }
            while (*q == ' ') q++;
            lf.name = q;
            size_t bar = lf.name.find('|');
            if (bar != std::string::npos) { lf.kind = lf.name.substr(bar + 1); lf.name.resize(bar); }
            if (lf.dt >= 0) r.fns.back().leaves.push_back(lf);
        }
    }
    fclose(f);
    if (r.driver < -1) {
        uint64_t want = (uint64_t)(-(r.driver + 2));
        r.driver = -1;
        for (size_t i = 0; i < r.fns.size(); i++) if ((r.fns[i].rva & 0x7fffffff) == want) r.driver = (int)i;
    }
    for (size_t i = 0; i < r.fns.size(); i++) {
        r.by_addr[r.base + r.fns[i].rva] = (int)i;
        r.fns[i].shape.resize(r.fns[i].leaves.size());
        r.fns[i].shape_set.resize(r.fns[i].leaves.size());
    }
    r.seen.assign(r.fns.size(), 0);
    return true;
}

// address of a leaf's data and its element count; false if unreachable this call
NI bool leaf_addr(const Leaf& l, char* cfa, char** out, int64_t* n) {
    char* a = cfa + l.root;
    for (auto& op : l.ops) {
        if (op.deref) {
            a = *(char**)a;
            if (!a || (uintptr_t)a < 0x10000) return false;
        } else a += op.add;
    }
    if (l.term == 'N') { *out = a; *n = 0; return true; }
    if (l.term == 'V') {
        char* b = *(char**)a;
        char* e = *(char**)(a + 8);
        if (!b || e < b) { *out = b; *n = 0; return true; }
        int64_t cnt = (e - b) / DT_SZ[l.dt];
        if (cnt > (1ll << 28)) return false;
        *out = b;
        *n = cnt;
        return true;
    }
    int64_t cnt = 1;
    for (auto d : l.dims) cnt *= d;
    *out = a;
    *n = cnt;
    return true;
}

NI std::vector<int64_t> leaf_shape(const Leaf& l, int64_t n) {
    if (l.term == 'V' || l.term == 'N') return {n};
    if (l.term == 'S') return {};
    return l.dims;
}

NI int lowp_level(const Rt& r, const Fn& fn, int dt) {
    if (dt != F64 && dt != F32) return 0;
    if (r.lowp_kind == 1) return dt == F64 ? 1 : 0;
    if (r.lowp_kind == 2) return 2;
    if (r.lowp_kind == 3) return 3;
    bool has_f64 = false;
    for (auto& l : fn.leaves) if ((l.io & 1) && l.dt == F64 && l.term != 'S') has_f64 = true;
    if (has_f64) return dt == F64 ? 1 : 0;
    return dt == F32 ? 2 : 1;
}

NI std::string tname(const Fn& fn, const char* io, const Leaf& l, uint64_t c) {
    return fn.name + "/" + io + "/" + l.name + "@" + std::to_string(c);
}

NI bool fn_named(const Fn& fn) {
    for (auto& l : fn.leaves) if (l.term == 'N') return true;
    return false;
}

NI bool capture(Rt& r, Fn& fn, Frame& fr, bool in) {
    const char* io = in ? "in" : "out";
    bool moved = false;
    std::vector<char> tmp;
    if (in) {  // budget for the whole call (inputs and outputs) checked up front
        size_t need = 0;
        for (auto& l : fn.leaves) {
            char* a;
            int64_t n;
            if (l.term == 'N') continue;  // size known only after reading; capped below by max_bytes
            if (leaf_addr(l, fr.cfa, &a, &n)) need += (size_t)n * DT_SZ[l.dt] * ((l.io & 1) + ((l.io >> 1) & 1));
        }
        if (fn.bytes + need > r.max_bytes_fn || r.truth.data.size() + need > r.max_bytes) { fn.capped = true; return false; }
    }
    for (size_t i = 0; i < fn.leaves.size(); i++) {
        const Leaf& l = fn.leaves[i];
        if (!(l.io & (in ? 1 : 2))) continue;
        char* a;
        int64_t n;
        if (!leaf_addr(l, fr.cfa, &a, &n)) continue;
        RootsOut ro;
        if (l.term == 'N') {  // named roots: the adapter lists the object's values; read-only (not restored)
            // only once training runs: before that the object may be half-built (getters can assert)
            if (r.driver_calls == 0) continue;
            auto it = roots_reg().find(l.kind);
            if (it == roots_reg().end()) continue;
            std::string key = fn.name + "/" + l.name;
            ro.lay = &r.root_names[key];
            it->second(a, roots_emit, &ro);
            ro.v.resize(ro.lay->names.size(), NAN);
            r.root_tensors.push_back({r.truth.idx.size(), key});
            a = (char*)ro.v.data();
            n = (int64_t)ro.v.size();
            if (!n) continue;
        }
        size_t len = (size_t)n * DT_SZ[l.dt];
        // start this call from its recorded inputs at low precision; not for a function with a named root:
        // its object cannot be restarted per call, so rounded inputs would accumulate along the run
        // (its low-precision outputs are its recorded outputs rounded)
        if (in && r.lowp && !fn_named(fn)) {
            const StRead::E* e = r.lowp_src.get(tname(fn, "in", l, fr.call));
            if (e && e->b - e->a == len && l.writable) {
                memcpy(a, r.lowp_src.ptr(e), len);
                round_buf(a, l.dt, (size_t)n, lowp_level(r, fn, l.dt));
            }
        }
        // perturbation: nonzero float elements move by N f32 ulp (zeros stay: a step below every scale is
        // absorbed); the first call of the function that has any nonzero element is the perturbed one
        if (in && r.perturb_ulp && !r.perturbed && fr.fn == r.perturb_fn && r.driver_calls > 0 && l.writable) {
            if (l.dt == F64) for (int64_t j = 0; j < n; j++) { double* d = (double*)a + j; if (*d == 0) continue; float f = (float)std::fabs(*d); double sp = (double)(std::nextafter(f, INFINITY) - f); *d += (*d > 0 ? 1 : -1) * sp * r.perturb_ulp; moved = true; }
            if (l.dt == F32) for (int64_t j = 0; j < n; j++) { float* d = (float*)a + j; if (*d == 0) continue; for (int u = 0; u < r.perturb_ulp; u++) *d = std::nextafter(*d, *d > 0 ? INFINITY : -INFINITY); moved = true; }
        }
        std::vector<int64_t> sh = leaf_shape(l, n);
        if (!fn.shape_set[i] || l.term == 'N') { fn.shape[i] = sh; fn.shape_set[i] = 1; }
        const void* src = a;
        if (!in && r.lowp) {
            tmp.assign(a, a + len);
            round_buf(tmp.data(), l.dt, (size_t)n, lowp_level(r, fn, l.dt));
            src = tmp.data();
        }
        r.truth.add(tname(fn, io, l, fr.call), l.dt, sh, src, len);
        fn.bytes += len;
        if (!in && r.lowp && l.writable) {
            // the rest of the run continues from the recorded (full precision) outputs: state that cannot be
            // restarted per call (named roots, unrecorded members) then follows the reference trajectory
            const StRead::E* e = r.lowp_src.get(tname(fn, "out", l, fr.call));
            if (e && e->b - e->a == len) memcpy(a, r.lowp_src.ptr(e), len);
        }
    }
    if (moved) r.perturbed = true;
    return true;
}

NI void write_meta(Rt& r) {
    if (r.meta_path.empty()) return;
    FILE* f = fopen((r.meta_path + ".tmp").c_str(), "wb");
    if (!f) return;
    fprintf(f, "{\"mode\":%d,\"k\":%llu,\"driver_calls\":%llu,\"record_s\":%.6f,\"truth_bytes\":%llu,\"inject_hits\":%llu,\"inject_miss\":%llu,\"inject_first_miss\":\"%s\",\"perturbed\":%s,\n\"fns\":[",
            r.mode, (unsigned long long)r.k, (unsigned long long)r.driver_calls, r.record_s, (unsigned long long)r.truth.data.size(),
            (unsigned long long)r.inject_hits, (unsigned long long)r.inject_miss, r.inject_first_miss.c_str(), r.perturbed ? "true" : "false");
    bool first = true;
    for (size_t i = 0; i < r.fns.size(); i++) {
        Fn& fn = r.fns[i];
        if (!fn.calls) continue;
        fprintf(f, "%s\n{\"rva\":\"%llx\",\"calls\":%llu,\"calls_recorded\":%llu,\"pre\":%llu,\"capped\":%s,\"leaves\":[", first ? "" : ",",
                (unsigned long long)fn.rva, (unsigned long long)fn.calls, (unsigned long long)fn.calls_recorded, (unsigned long long)fn.pre, fn.capped ? "true" : "false");
        first = false;
        bool f2 = true;
        for (size_t j = 0; j < fn.leaves.size(); j++) {
            if (!fn.shape_set[j]) continue;
            fprintf(f, "%s{\"name\":\"%s\",\"shape\":[", f2 ? "" : ",", fn.leaves[j].name.c_str());
            for (size_t d = 0; d < fn.shape[j].size(); d++) fprintf(f, "%s%lld", d ? "," : "", (long long)fn.shape[j][d]);
            fprintf(f, "]}");
            f2 = false;
        }
        fprintf(f, "]}");
    }
    fprintf(f, "],\n\"order\":[");
    for (size_t i = 0; i < r.first_order.size(); i++) fprintf(f, "%s\"%llx\"", i ? "," : "", (unsigned long long)r.fns[r.first_order[i]].rva);
    fprintf(f, "],\n\"edges\":[");
    first = true;
    for (auto& e : r.edges) {
        fprintf(f, "%s[\"%llx\",\"%llx\",%llu]", first ? "" : ",", (unsigned long long)(e.first.first < 0 ? 0 : r.fns[e.first.first].rva),
                (unsigned long long)r.fns[e.first.second].rva, (unsigned long long)e.second);
        first = false;
    }
    fprintf(f, "],\n\"rng\":[");
    first = true;
    for (auto& kv : r.rng) {
        fprintf(f, "%s{\"caller\":\"%llx\",\"kind\":\"%s\",\"dtype\":\"%s\",\"calls\":%llu,\"draws\":%llu}", first ? "" : ",",
                (unsigned long long)(kv.first.caller < 0 ? 0 : r.fns[kv.first.caller].rva), RNG_KIND[kv.first.kind], DT_SPEC[RNG_DT[kv.first.kind]],
                (unsigned long long)kv.second.calls, (unsigned long long)kv.second.draws);
        first = false;
    }
    fprintf(f, "],\n\"root_names\":{");
    first = true;
    for (auto& kv : r.root_names) {
        fprintf(f, "%s\"%s\":[", first ? "" : ",", kv.first.c_str());
        for (size_t i = 0; i < kv.second.names.size(); i++) fprintf(f, "%s\"%s\"", i ? "," : "", kv.second.names[i].c_str());
        fprintf(f, "]");
        first = false;
    }
    fprintf(f, "},\"note\":\"%s\"}\n", r.note.c_str());
    fclose(f);
    remove(r.meta_path.c_str());
    rename((r.meta_path + ".tmp").c_str(), r.meta_path.c_str());
}

NI std::string site_name(Rt& r, const RngKey& k) {
    std::string caller = k.caller < 0 ? "<toplevel>" : r.fns[k.caller].name;
    return caller + "." + RNG_KIND[k.kind];
}

NI void finish(Rt& r) {
    if (r.finished) return;
    r.finished = true;
    r.record_s = now_s() - r.t0;
    if (r.mode == 2) {
        for (auto& f : r.fns) if (f.rec) f.calls_recorded = std::min(f.calls_recorded, f.calls);
        if (!r.root_tensors.empty()) {  // named-root vectors padded (NaN) to their layout's final length
            Store s2;
            size_t j = 0;
            for (size_t i = 0; i < r.truth.idx.size(); i++) {
                const Tensor& t = r.truth.idx[i];
                const char* p = r.truth.data.data() + t.off;
                if (j < r.root_tensors.size() && r.root_tensors[j].first == i) {
                    size_t L = r.root_names[r.root_tensors[j].second].names.size();
                    std::vector<double> v(L, NAN);
                    memcpy(v.data(), p, std::min(t.len, L * 8));
                    s2.add(t.name, t.dt, {(int64_t)L}, v.data(), L * 8);
                    j++;
                } else s2.add(t.name, t.dt, t.shape, p, t.len);
            }
            r.truth = std::move(s2);
        }
        if (!r.truth_path.empty()) r.truth.write(r.truth_path, {{"k", std::to_string(r.driver_calls)}});
        if (!r.rng_path.empty()) {
            Store s;
            for (auto& kv : r.rng) {
                std::string sn = site_name(r, kv.first);
                int dt = RNG_DT[kv.first.kind];
                for (auto& pc : kv.second.per_call) {
                    std::vector<char> b(pc.second.size() * DT_SZ[dt]);
                    for (size_t i = 0; i < pc.second.size(); i++) {
                        if (DT_SZ[dt] == 8) memcpy(&b[i * 8], &pc.second[i], 8);
                        else { uint32_t v = (uint32_t)pc.second[i]; memcpy(&b[i * 4], &v, 4); }
                    }
                    s.add(sn + "@" + std::to_string(pc.first), dt, {(int64_t)pc.second.size()}, b.data(), b.size());
                }
            }
            s.write(r.rng_path, {});
        }
    }
    write_meta(r);
    if (!r.done_path.empty()) {
        FILE* f = fopen(r.done_path.c_str(), "wb");
        if (f) { fprintf(f, "{\"k\":%llu}\n", (unsigned long long)r.driver_calls); fclose(f); }
    }
}

NI void at_exit_hook() { if (R && R->mode && R->mode != 3) finish(*R); }

NI void init() {
    static bool once = false;
    if (once) return;
    once = true;
    const char* m = getenv("TFA_REC_MODE");
    if (!m || !*m) return;
    R = new Rt();
    Rt& r = *R;
    r.base = image_base();
    r.t0 = now_s();
    r.mode = !strcmp(m, "discover") ? 1 : !strcmp(m, "record") ? 2 : !strcmp(m, "speed") ? 3 : 0;
    auto env = [](const char* n) { const char* v = getenv(n); return std::string(v ? v : ""); };
    if (r.mode == 3) return;  // speed: patched lazily by the static initializer below
    if (r.mode == 0) return;
    if (!load_plan(r, env("TFA_REC_PLAN").c_str())) { fprintf(stderr, "tfa_rec: cannot read plan %s\n", env("TFA_REC_PLAN").c_str()); r.mode = 0; return; }
    r.meta_path = env("TFA_REC_META");
    r.truth_path = env("TFA_REC_TRUTH");
    r.rng_path = env("TFA_REC_RNG_OUT");
    r.done_path = env("TFA_REC_DONE");
    r.k = strtoull(env("TFA_REC_K").c_str(), nullptr, 10);
    if (!env("TFA_REC_DISCOVER_S").empty()) r.discover_s = atof(env("TFA_REC_DISCOVER_S").c_str());
    if (!env("TFA_REC_MAX_MB_FN").empty()) r.max_bytes_fn = (size_t)(atof(env("TFA_REC_MAX_MB_FN").c_str()) * 1048576.0);
    std::string inj = env("TFA_REC_INJECT");
    if (!inj.empty()) r.injecting = r.inject.load(inj.c_str());
    std::string lp = env("TFA_REC_LOWP_FROM");
    if (!lp.empty()) {
        r.lowp = r.lowp_src.load(lp.c_str());
        std::string k = env("TFA_REC_LOWP");
        r.lowp_kind = k == "f32" ? 1 : k == "bf16" ? 2 : k == "f16" ? 3 : 0;
    }
    r.perturb_ulp = atoi(env("TFA_REC_PERTURB_ULP").c_str());
    atexit(at_exit_hook);
    r.ready = true;
}

// ---- speed build: patch the driver's entry
NI void speed_patch() {
    const char* m = getenv("TFA_REC_MODE");
    if (!m || strcmp(m, "speed")) return;
    init();
    const char* rv = getenv("TFA_REC_DRIVER_RVA");
    const char* sf = getenv("TFA_REC_STEPS");
    if (!rv || !sf) return;
    R->steps = fopen(sf, "ab");
    unsigned char* p = (unsigned char*)(image_base() + strtoull(rv, nullptr, 16));
    for (int i = 0; i < 5; i++)
        if (p[i] != 0x90) { fprintf(stderr, "tfa_rec: driver entry %s has no 5-byte NOP pad (build with -fpatchable-function-entry=5,0)\n", rv); return; }
    int64_t rel = (int64_t)((uintptr_t)&tfa_tramp - ((uintptr_t)p + 5));
    if (rel > INT32_MAX || rel < INT32_MIN) { fprintf(stderr, "tfa_rec: trampoline out of range\n"); return; }
    unsigned char code[5] = {0xE8};
    int32_t r32 = (int32_t)rel;
    memcpy(code + 1, &r32, 4);
#if defined(_WIN32)
    DWORD old;
    VirtualProtect(p, 5, PAGE_EXECUTE_READWRITE, &old);
    memcpy(p, code, 5);
    VirtualProtect(p, 5, old, &old);
    FlushInstructionCache(GetCurrentProcess(), p, 5);
#else
    long pg = sysconf(_SC_PAGESIZE);
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)(pg - 1);
    mprotect((void*)a, pg * 2, PROT_READ | PROT_WRITE | PROT_EXEC);
    memcpy(p, code, 5);
    mprotect((void*)a, pg * 2, PROT_READ | PROT_EXEC);
#endif
}

struct SpeedInit { NI SpeedInit() { speed_patch(); } } speed_init_obj;

}  // namespace

extern "C" {

NI void tfa_register_roots(const char* kind, tfa_roots_fn fn) { roots_reg()[kind] = fn; }

NI void tfa_step_tick() {
    if (!R || !R->steps) return;
    fprintf(R->steps, "%.9f measure step=%llu\n", now_s(), (unsigned long long)R->steps_n++);
    fflush(R->steps);
}

NI void tfa_enter_impl(void* fnp, void* /*site*/, char* rsp, char* rbp) {
    if (!R) { init(); if (!R) return; }
    Rt& r = *R;
    if (!r.ready || r.finished || r.in_rt) return;
    auto it = r.by_addr.find((uintptr_t)fnp);
    if (it == r.by_addr.end()) return;
    r.in_rt = true;
    int idx = it->second;
    Fn& fn = r.fns[idx];
    int parent = r.stack.empty() ? -1 : r.stack.back().fn;
    if (!r.seen[idx]) { r.seen[idx] = 1; r.first_order.push_back(idx); }
    if (r.mode == 1) {
        r.edges[{parent, idx}]++;
        if ((++r.tick & 0xFFF) == 0 && now_s() - r.t0 > r.discover_s) {
            fn.calls++;
            r.note = "discover time budget reached";
            finish(r);
            fflush(nullptr);
            _Exit(0);
        }
    }
    Frame fr{idx, (fn.cfa_reg == 6 ? rbp : rsp) + fn.cfa_off, fn.calls, false};
    fn.calls++;
    if (idx == r.driver) r.driver_calls++;
    if (r.driver_calls == 0) fn.pre = fn.calls;
    if (r.mode == 2 && fn.rec && !fn.capped && fr.call == fn.calls_recorded) {
        fr.rec = capture(r, fn, fr, true);
        if (fr.rec) fn.calls_recorded++;
    }
    r.stack.push_back(fr);
    r.in_rt = false;
}

NI void tfa_exit_impl(void* fnp, void* /*site*/, char* /*rsp*/, char* /*rbp*/) {
    if (!R || !R->ready || R->finished || R->in_rt) return;
    Rt& r = *R;
    if (r.stack.empty()) return;
    auto it = r.by_addr.find((uintptr_t)fnp);
    if (it == r.by_addr.end()) return;
    r.in_rt = true;
    // unwind frames skipped by exceptions / longjmp
    while (!r.stack.empty() && r.stack.back().fn != it->second) r.stack.pop_back();
    if (r.stack.empty()) { r.in_rt = false; return; }
    Frame fr = r.stack.back();
    r.stack.pop_back();
    Fn& fn = r.fns[fr.fn];
    if (fr.rec) {
        capture(r, fn, fr, false);
    }
    if (fr.fn == r.driver && r.mode == 2 && r.k && r.driver_calls >= r.k) {
        finish(r);
        fflush(nullptr);
        _Exit(0);
    }
    r.in_rt = false;
}

NI unsigned long long tfa_rng_draw(int kind, unsigned long long value) {
    if (!R) init();
    if (!R || !R->ready || R->finished || R->mode != 2) return value;
    Rt& r = *R;
    int caller = r.stack.empty() ? -1 : r.stack.back().fn;
    uint64_t c = caller < 0 ? 0 : r.fns[caller].calls - 1;
    // the caller's current call: the innermost frame of that function
    if (caller >= 0) c = r.stack.back().call;
    RngKey key{caller, kind};
    RngSite& s = r.rng[key];
    if (s.last_call != c) { s.calls++; s.last_call = c; }
    if (r.injecting) {
        std::string n = site_name(r, key) + "@" + std::to_string(c);
        const StRead::E* e = r.inject.get(n);
        size_t& pos = r.inject_pos[n];
        int64_t cnt = e ? e->shape.empty() ? 1 : e->shape[0] : 0;
        if (e && (int64_t)pos < cnt) {
            const char* p = r.inject.ptr(e);
            if (DT_SZ[RNG_DT[kind]] == 8) memcpy(&value, p + pos * 8, 8);
            else { uint32_t v; memcpy(&v, p + pos * 4, 4); value = v; }
            pos++;
            r.inject_hits++;
        } else {
            if (!r.inject_miss) r.inject_first_miss = n + "#" + std::to_string(pos);
            r.inject_miss++;
        }
    }
    s.draws++;
    s.per_call[c].push_back(value);
    return value;
}

#undef rand
NI int tfa_rand(void) { return (int)tfa_rng_draw(0, (unsigned long long)rand()); }

}  // extern "C"
