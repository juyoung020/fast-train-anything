# flame/blis

## 개요
GEMM = 마이크로커널 주위 5중 루프 + 패킹. 새 장비는 마이크로커널과 블록 크기만 바꾼다. AMD AOCL-BLAS 의 바탕.

## 속도 주장
문서 그래프(Performance.md) 외 수치 인용 없음.

## 기법
### 5중 루프 (`five-loop-gemm-blocking`)
`config/haswell/bli_cntx_init_haswell.c`: dgemm MR=6, NR=8, MC=72, KC=256, NC=4080 (열 순서 s,d,c,z). jc(NC,L3) → pc(KC) → ic(MC,L2) → jr → ir → 커널. 4개 루프 병렬(trsm 은 3개).

### 패킹 (`gemm-operand-packing`) — `docs/KernelsHowTo.md`.

### 레지스터 블록 마이크로커널 (`register-blocked-microkernel`)
```asm
vxorpd( ymm4, ymm4, ymm4)  // vzeroall is expensive
vbroadcastsd(mem(rax, 0*8-128), ymm2)
vfmadd231pd(ymm0, ymm2, ymm4) ; vfmadd231pd(ymm1, ymm2, ymm5)
```
16개 ymm = 누산 12 + B 2 + A 2. `-128` 오프셋으로 8비트 변위 인코딩 사용(명령 길이 단축).

### 해석적 캐시 모델 (`analytical-cache-blocksize-model`)
`kernels/armsve/3/bli_armsve_utils.c`: L1 연관도 W 중 1웨이는 C 용, 나머지를 A:B = mr:nr 로 나눠 kc 산출.

### 작은 행렬 무패킹 경로 (`small-matrix-no-pack-path`)
MT/NT/KT=201 미만이면 sup 커널. RL 소형 MLP 에 직접 해당.

### 과다구독 방지 (`thread-oversubscription-guard`)
스레딩 기본 꺼짐, 루프별 스레드 수 환경변수.

## 학습에 쓰는 법
- 정책 MLP(배치 64, 은닉 256) 는 sup 영역. 패킹 없는 커널 + 스레드 1.
- 환경 워커 병렬과 BLAS 스레드 곱이 코어 수를 넘지 않게.

## 출처
- https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/kernels/haswell/3/bli_gemm_haswell_asm_d6x8.c
- https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/config/haswell/bli_cntx_init_haswell.c
- https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/kernels/armsve/3/bli_armsve_utils.c
- https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/docs/Multithreading.md
