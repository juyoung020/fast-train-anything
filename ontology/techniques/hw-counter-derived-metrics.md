# 하드웨어 카운터 이벤트 묶음과 공식으로 FLOP/s·DRAM 대역폭·연산 강도·벡터화율을 계산 (`hw-counter-derived-metrics`)

- 분류: `diagnose`
- 병목: `compute-bound`, `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [RRZE-HPC/likwid](../../analyses/RRZE-HPC__likwid.md)

- 근거: [groups/skylakeX/MEM_DP.txt · METRICS](https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/groups/skylakeX/MEM_DP.txt), [groups/zen4/MEM.txt · METRICS](https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/groups/zen4/MEM.txt)
- 학습에 쓰는 법: CPU 환경 시뮬이 메모리 바운드인지(연산 강도 < 머신 균형) 확인하고 벡터화율이 낮으면 SoA·SIMD로
- 함정: FP_ARITH 카운터는 FMA를 2 FLOP으로 세지만 마스크된 AVX-512 레인은 구분 못 함
- 함정: 메모리 컨트롤러(MBOX) 카운터는 소켓 단위 — 스레드별 귀속 불가

```
DP [MFLOP/s]  1.0E-06*(PMC0*2.0+PMC1+PMC2*4.0+PMC3*8.0)/time
Memory bandwidth [MBytes/s] 1.0E-06*(MBOX0C0+...+MBOX5C1)*64.0/time
Operational intensity [FLOP/Byte] (PMC0*2.0+PMC1+PMC2*4.0+PMC3*8.0)/((MBOX...)*64.0)
Vectorization ratio [%] 100*(PMC0+PMC2)/(PMC0+PMC1+PMC2)
```

