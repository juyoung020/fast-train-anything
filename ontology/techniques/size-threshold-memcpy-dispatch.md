# 복사 크기별로 memcpy(작음) / rep movsb(ERMS) / 비시간 저장(큰 전송) 경로를 고르는 디스패치 (`size-threshold-memcpy-dispatch`)

- 분류: `simd-intrinsics`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openucx/ucx](../../analyses/openucx__ucx.md)

- 근거: [src/ucs/arch/x86_64/cpu.c · ucs_x86_nt_buffer_transfer](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/arch/x86_64/cpu.c), [src/ucs/arch/x86_64/cpu_nt_avx2.inl · ucs_x86_avx2_nt_tail_copy](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/arch/x86_64/cpu_nt_avx2.inl)
- 학습에 쓰는 법: 큰 관측·리플레이 버퍼를 CPU 에서 공유메모리로 넘길 때 다시 안 읽을 목적지는 NT 저장, 작은 건 memcpy
- 함정: 원본 쪽 NT 프리페치는 하지 않음 — Modified 상태 줄을 NT 프리페치하면 쓰기 되돌림이 생겨 쓰기 압력이 두 배(주석)
- 함정: 3072B 미만은 벡터·NT 준비 비용이 더 커서 memcpy
- 함정: 임계값은 CPU 벤더별 표(ucs_cpu_builtin_memcpy)로 다름

```
const size_t min_nt_buffer_transfer_size = 3072;
if (ucs_likely(len < min_nt_buffer_transfer_size)) { memcpy(dst, src, len); return; }
/* force nontemporal stores for large transfers */
if (ucs_unlikely(total_len > ucs_global_opts.arch.nt_dest_threshold)) hint = UCS_ARCH_MEMCPY_NT_DEST;
if (hint & UCS_ARCH_MEMCPY_NT_DEST) { ucs_x86_nt_dst_buffer_transfer(dst, src, len); return; }
if (len > ucs_global_opts.arch.builtin_memcpy_min) { ucs_x86_memcpy_erms(dst, src, len); return; }
```

