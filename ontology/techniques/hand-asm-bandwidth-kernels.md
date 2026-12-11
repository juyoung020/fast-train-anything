# 4배 언롤·zmm 레지스터·비시간(NT) 저장을 쓴 손 어셈블리 스트림 커널로 실측 대역폭 천장 (`hand-asm-bandwidth-kernels`)

- 분류: `simd-intrinsics`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [RRZE-HPC/likwid](../../analyses/RRZE-HPC__likwid.md)

- 근거: [bench/x86-64/stream_mem_avx512.ptt · LOOP 32 (vmovntpd)](https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/bench/x86-64/stream_mem_avx512.ptt), [bench/x86-64/stream_avx512_fma.ptt · vfmadd213pd](https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/bench/x86-64/stream_avx512_fma.ptt), [bench/armv8/add_sve512.ptt · SVE 커널](https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/bench/armv8/add_sve512.ptt)
- 학습에 쓰는 법: CPU 쪽 대용량 버퍼 초기화·복사(리플레이 버퍼 쓰기)는 NT 저장으로 RFO 트래픽 제거
- 함정: NT 저장은 데이터가 캐시에 안 남으므로 바로 다시 읽을 데이터엔 손해
- 함정: 일반 저장은 쓰기 할당(RFO)으로 실제 트래픽이 1.33배(트라이어드 24→32 B/iter)

```
LOOP 32
vmovaps    zmm1, [STR1 + GPR1*8]
vmovaps    zmm2, [STR1 + GPR1*8+64]
vfmadd213pd zmm1, zmm5, [STR2 + GPR1*8]
vmovntpd    [STR0 + GPR1*8]   , zmm1     ; 캐시 우회 저장(쓰기 할당 읽기 제거)
```

