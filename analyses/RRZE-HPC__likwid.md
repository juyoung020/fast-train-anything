# RRZE-HPC/likwid

## 개요
리눅스 HPC 성능 도구: perfctr(하드웨어 카운터), pin(스레드 고정), bench(어셈블리 마이크로벤치), topology, powermeter, marker API.

## 기법
### 카운터 파생 지표 (`hw-counter-derived-metrics`)
`groups/skylakeX/MEM_DP.txt`: FP_ARITH 128/256/512B·스칼라 카운터 × 2/4/8/1 = DP FLOP/s, IMC CAS_COUNT×64 B = DRAM 대역폭, 둘의 비 = 연산 강도(roofline x축), 벡터화율.
### 마커 구간 (`marker-region-counters`)
`LIKWID_MARKER_START("step")` ~ STOP.
### 스레드 고정 (`pthread-create-pinning`)
`pthread-overload.c`: `dlsym(RTLD_NEXT,"pthread_create")`로 원본 저장, 새 스레드를 순서대로 코어에 고정. `LIKWID_SKIP` 16진 마스크로 런타임 관리 스레드 제외.
### 손 어셈블리 대역폭 커널 (`hand-asm-bandwidth-kernels`)
```asm
LOOP 32                       ; 반복당 32 double = 4 zmm
vmovaps zmm1, [STR1+GPR1*8]  ; ... 4개 독립 레지스터로 언롤
vfmadd213pd zmm1, zmm5, [STR2+GPR1*8]
vmovntpd [STR0+GPR1*8], zmm1 ; NT 저장: RFO 제거
```
SVE 128/256/512 판도 있음.

## 학습에 쓰는 법
CPU 시뮬 환경: perfctr로 연산 강도 확인 → 메모리 바운드면 데이터 축소·SoA, 계산 바운드면 벡터화율 확인. 수집 워커는 likwid-pin으로 코어 고정.

## 출처
- https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/groups/skylakeX/MEM_DP.txt
- https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/src/pthread-overload/pthread-overload.c
- https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/bench/x86-64/stream_mem_avx512.ptt
- https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/bench/x86-64/stream_avx512_fma.ptt
