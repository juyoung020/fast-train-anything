typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;

struct Alloc { u64 start; u64 end; u64 shadow; u64 rshadow; };
struct Wr { u64 nlo; u64 hi; u32 sizes; u32 pad; };
struct Err {
    u32 kind; u32 flags; u64 pc; u64 addr; u32 size; u32 other;
    u32 bx, by, bz, tx, ty, tz; u32 valid; u32 pad;
};
struct Seen { u64 key; u32 count; u32 idx; };
struct View {
    const Alloc* allocs; u32 n_allocs; u32 mode;
    Err* errs; u32* err_count; u32 max_errs; u32 race_slots;
    Seen* seen; u32 seen_mask; u32 race_words;
    u64* race_shadow; u64* race_epoch; u64* race_owner; u32 launch_seq; u32 pad;
    u8* sync; u32 sync_slots; u32 pad2; Wr* wr;
};

#define M_MEM 1u
#define M_INIT 2u
#define M_RACE 4u
#define M_SYNC 8u
#define M_NAN 16u
#define F_READ 1u
#define F_WRITE 2u
#define F_ATOM 4u
#define F_PREFETCH 8u
#define F_STRONG 0x70u
#define K_OOB_GLOBAL 1u
#define K_OOB_SHARED 2u
#define K_UNINIT 3u
#define K_RAW 4u
#define K_WAR 5u
#define K_WAW 6u
#define K_MISALIGNED 7u
#define K_SYNC_DIV 8u
#define K_SYNC_MISS 9u
#define K_GRAW 10u
#define K_GWAR 11u
#define K_GWAW 12u
#define SYNC_BYTES 4192ull
#define PCMASK 0xfffffffffffull

__device__ __forceinline__ u32 lin_tid() { return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z); }
__device__ __forceinline__ u32 lin_bid() { return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z); }
__device__ __noinline__ void fta_report(View* v, u32 kind, u64 pc, u64 addr, u32 size, u32 flags, u32 other) {
    u64 key = ((u64)kind << 56) ^ pc ^ 0x9e3779b97f4a7c15ull;
    u32 h = (u32)((key * 0xff51afd7ed558ccdull) >> 40) & v->seen_mask;
    for (int p = 0; p < 16; ++p) {
        Seen* s = &v->seen[(h + p) & v->seen_mask];
        u64 k = s->key;
        if (k == 0) k = atomicCAS(&s->key, 0ull, key);
        if (k == 0) {
            u32 i = atomicAdd(v->err_count, 1u);
            s->idx = i;
            atomicAdd(&s->count, 1u);
            if (i < v->max_errs) {
                volatile Err* e = &v->errs[i];
                e->kind = kind; e->flags = flags; e->pc = pc; e->addr = addr; e->size = size; e->other = other;
                e->bx = blockIdx.x; e->by = blockIdx.y; e->bz = blockIdx.z; e->tx = threadIdx.x; e->ty = threadIdx.y; e->tz = threadIdx.z;
                __threadfence_system();
                e->valid = 1;
                __threadfence_system();
            }
            return;
        }
        if (k == key) { atomicAdd(&s->count, 1u); return; }
    }
    atomicAdd(v->err_count + 1, 1u);
}

extern "C" __device__ __noinline__ int fta_global(void* ud, u64 pc, void* ptr, u32 size, u32 flags, const void* pdata) {
    View* v = (View*)ud;
    if (!v || (flags & F_PREFETCH)) return 0;
    u64 a = (u64)ptr;
    u32 lo = 0, hi = v->n_allocs;
    while (lo < hi) { u32 m = (lo + hi) >> 1; if (v->allocs[m].start <= a) lo = m + 1; else hi = m; }
    const Alloc* al = lo ? &v->allocs[lo - 1] : 0;
    if (!al || a + size > al->end) {
        if (v->mode & M_MEM) { fta_report(v, K_OOB_GLOBAL, pc, a, size, flags, 0); return 1; }
        return 0;
    }
    if ((v->mode & M_MEM) && size > 1 && (a & (size - 1))) { fta_report(v, K_MISALIGNED, pc, a, size, flags, 0); return 1; }
    if ((v->mode & M_NAN) && v->wr && (flags & (F_WRITE | F_ATOM))) {
        Wr* w = &v->wr[lo - 1];
        atomicMax(&w->nlo, ~a);
        atomicMax(&w->hi, a + size);
        atomicOr(&w->sizes, size);
    }
    if ((v->mode & M_RACE) && al->rshadow && !(flags & (F_ATOM | F_PREFETCH | F_STRONG)) && (flags & (F_READ | F_WRITE)) != (F_READ | F_WRITE)) {
        u64 seq = (u64)((v->launch_seq % 0xfffffu) + 1u) << 33;
        u32 bid = lin_bid();
        u64 mine = seq | ((u64)bid << 1);
        u64* sh = (u64*)al->rshadow + ((a - al->start) >> 2);
        u32 nw = (u32)(((a & 3ull) + size + 3ull) >> 2);
        for (u32 i = 0; i < nw && a + 4ull * i < al->end; ++i) {
            u64* ent = sh + i;
            if (flags & F_WRITE) {
                u64 old = atomicExch(ent, mine | 1ull);
                if ((old & ~0x1ffffffffull) == seq && (u32)((old >> 1) & 0xffffffffull) != bid) {
                    fta_report(v, (old & 1ull) ? K_GWAW : K_GWAR, pc, a, size, flags, (u32)(old >> 1)); break;
                }
            } else {
                u64 old = *(volatile u64*)ent;
                bool same = (old & ~0x1ffffffffull) == seq;
                if (same && (old & 1ull) && (u32)((old >> 1) & 0xffffffffull) != bid) { fta_report(v, K_GRAW, pc, a, size, flags, (u32)(old >> 1)); break; }
                if (!(same && (old & 1ull))) *(volatile u64*)ent = mine;
            }
        }
    }
    if ((v->mode & M_INIT) && al->shadow) {
        u8* sh = (u8*)al->shadow + (a - al->start);
        if (flags & (F_WRITE | F_ATOM)) {
            for (u32 i = 0; i < size; ++i) sh[i] = 1;
        } else {
            u32 mask = pdata ? *(const u32*)pdata : 0xffffffffu;
            for (u32 i = 0; i < size; ++i) {
                if (((mask >> i) & 1u) && !sh[i]) { fta_report(v, K_UNINIT, pc, a + i, size, flags, 0); break; }
            }
        }
    }
    return 0;
}
__device__ __forceinline__ u32 claim_gen(View* v, u32 slot, u32 bid) {
    u64* o = &v->race_owner[slot];
    u64 want = ((u64)(v->launch_seq & 0xffffffu) << 40) | ((u64)(bid & 0xfffffu) << 20);
    u64 cur = *(volatile u64*)o;
    while ((cur & ~0xfffffull) != want) {
        u64 nw = want | ((cur + 1) & 0xfffffull);
        u64 old = atomicCAS(o, cur, nw);
        if (old == cur) { cur = nw; break; }
        cur = old;
    }
    return (u32)(cur & 0xfffffull);
}
#define TAGMASK 0xfffff80000000000ull
__device__ __forceinline__ u64 epoch_word(View* v, u32 slot, u32 bid, u32 tid) {
    u64 tag = ((u64)(claim_gen(v, slot, bid) | 0x100000u)) << 43;
    u64* ep = &v->race_epoch[(u64)slot * 1024 + tid];
    u64 e = *ep;
    if ((e & TAGMASK) != tag) { e = tag; *ep = e; }
    return e;
}

extern "C" __device__ __noinline__ int fta_shared(void* ud, u64 pc, void* ptr, u32 size, u32 flags, const void* pdata) {
    View* v = (View*)ud;
    if (!v) return 0;
    u32 off = (u32)(u64)ptr;
    if (!(v->mode & M_RACE) || (flags & (F_ATOM | F_PREFETCH)) || !v->race_slots) return 0;
    u32 bid = lin_bid(), tid = lin_tid();
    if (tid >= 1024) return 0;
    u32 slot = bid % v->race_slots;
    u64 e = epoch_word(v, slot, bid, tid);
    u64 tag = e & TAGMASK;
    u32 epoch = (u32)(e >> 12) & 0xfffffu, wep = (u32)e & 0xfffu, warp = tid >> 5;
    u64 mine = tag | ((u64)tid << 32) | ((u64)epoch << 12) | wep;
    bool wr = flags & F_WRITE;
    for (u32 w = off >> 2; w <= (off + size - 1) >> 2; ++w) {
        if (w >= v->race_words) break;
        u64* ent = &v->race_shadow[((u64)slot * v->race_words + w) * 2];
        u64 W = ent[0], R = ent[1];
        #define CONFLICT(X, many_ok) (((X) & TAGMASK) == tag && (u32)(((X) >> 12) & 0xfffffu) == epoch && \
            ((((X) >> 42) & 1u) ? (many_ok) : ((u32)(((X) >> 32) & 0x3ffu) != tid && \
            !((((u32)((X) >> 32) & 0x3ffu) >> 5) == warp && (u32)((X) & 0xfffu) != wep))))
        if (wr) {
            if (CONFLICT(W, true)) fta_report(v, K_WAW, pc, off, size, flags, (u32)(W >> 32) & 0x3ffu);
            else if (CONFLICT(R, true)) fta_report(v, K_WAR, pc, off, size, flags, (u32)(R >> 32) & 0x3ffu);
            atomicExch(&ent[0], mine);
        } else {
            if (CONFLICT(W, true)) fta_report(v, K_RAW, pc, off, size, flags, (u32)(W >> 32) & 0x3ffu);
            bool other_reader = (R & TAGMASK) == tag && (u32)((R >> 12) & 0xfffffu) == epoch && (u32)((R >> 32) & 0x3ffu) != tid;
            ent[1] = other_reader ? (mine | (1ull << 42)) : mine;
        }
        #undef CONFLICT
    }
    return 0;
}

__device__ __forceinline__ u32 block_threads() { return blockDim.x * blockDim.y * blockDim.z; }

__device__ void sync_arrive(View* v, u64 pc, u32 bar, u32 count) {
    u32 bid = lin_bid(), tid = lin_tid(), n = block_threads();
    if (bid >= v->sync_slots || tid >= 1024 || bar != 0 || (count != 0 && count < ((n + 31u) & ~31u))) return;
    u32* s = (u32*)(v->sync + (u64)bid * SYNC_BYTES);
    u64* pcs = (u64*)(s + 8);
    u32* cnt = s + 24;
    u32 e = cnt[tid];
    cnt[tid] = e + 1u;
    atomicMax(&s[0], e + 1u);
    u64 tagged = ((u64)((e & 0xfffffu) + 1u) << 44) | (pc & PCMASK);
    u64* slot = &pcs[e & 7u];
    u64 cur = *(volatile u64*)slot;
    while (true) {
        if (cur != 0 && (cur >> 44) == (tagged >> 44)) {
            if (cur != tagged) fta_report(v, K_SYNC_DIV, pc, (pc & ~PCMASK) | (cur & PCMASK), e, 0, 0);
            return;
        }
        if (cur != 0 && (cur >> 44) > (tagged >> 44)) return;
        u64 old = atomicCAS(slot, cur, tagged);
        if (old == cur) return;
        cur = old;
    }
}

extern "C" __device__ __noinline__ int fta_block_exit(void* ud, u64 pc) {
    View* v = (View*)ud;
    if (!v || !(v->mode & M_SYNC)) return 0;
    u32 bid = lin_bid(), tid = lin_tid(), n = block_threads();
    if (bid >= v->sync_slots || tid >= 1024) return 0;
    u32* s = (u32*)(v->sync + (u64)bid * SYNC_BYTES);
    u64* pcs = (u64*)(s + 8);
    u32 e = s[24 + tid];
    atomicMax(&s[1], ~e);
    __threadfence();
    u32 done = atomicAdd(&s[2], 1u) + 1u;
    if (done != n) return 0;
    __threadfence();
    u32 mx = atomicAdd(&s[0], 0u), mn = ~atomicAdd(&s[1], 0u);
    if (mn >= mx) return 0;
    u64 b = pcs[mn & 7u];
    u64 bpc = ((b >> 44) == (u64)((mn & 0xfffffu) + 1u)) ? ((pc & ~PCMASK) | (b & PCMASK)) : pc;
    fta_report(v, K_SYNC_MISS, bpc, pc, mn, 0, mx);
    return 0;
}

extern "C" __device__ __noinline__ int fta_barrier(void* ud, u64 pc, u32 bar, u32 count, u32 flags) {
    View* v = (View*)ud;
    if (!v) return 0;
    if ((v->mode & M_SYNC) && v->sync) sync_arrive(v, pc, bar, count);
    if (!(v->mode & M_RACE) || !v->race_slots) return 0;
    u32 bid = lin_bid(), tid = lin_tid();
    if (tid >= 1024) return 0;
    u32 slot = bid % v->race_slots;
    u64 e = epoch_word(v, slot, bid, tid);
    u32 epoch = ((u32)(e >> 12) + 1u) & 0xfffffu;
    v->race_epoch[(u64)slot * 1024 + tid] = (e & TAGMASK) | ((u64)epoch << 12);
    return 0;
}

extern "C" __device__ __noinline__ int fta_syncwarp(void* ud, u64 pc, u32 mask) {
    View* v = (View*)ud;
    if (!v || !(v->mode & M_RACE) || !v->race_slots) return 0;
    u32 bid = lin_bid(), tid = lin_tid();
    if (tid >= 1024) return 0;
    u32 slot = bid % v->race_slots;
    u64 e = epoch_word(v, slot, bid, tid);
    v->race_epoch[(u64)slot * 1024 + tid] = (e & ~0xfffull) | ((e + 1) & 0xfffull);
    return 0;
}
