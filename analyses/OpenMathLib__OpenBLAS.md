# OpenMathLib/OpenBLAS

## 개요
GotoBLAS2 계승. 코어별 어셈블리 커널 + DYNAMIC_ARCH 단일 바이너리. NumPy/SciPy 기본 BLAS.

## 속도 주장
README 에 정량 수치 없음.

## 기법
### 블록 루프 + 절반 쪼개기 (`five-loop-gemm-blocking`)
`driver/level3/level3.c`: 남은 k 가 GEMM_Q 의 2배 미만이면 반으로 나눠 마지막 블록이 작아지지 않게, gemm_p 는 `l2size=P*Q` 를 유지하도록 재계산.

### 패킹-커널 교차 (`gemm-operand-packing`)
```c
/* First, we have to move data A to L2 cache */
ICOPY_OPERATION(min_l, min_i, a, lda, ls, m_from, sa);
for (jjs...) { OCOPY_OPERATION(...);  KERNEL_OPERATION(...); }
```
B 를 3×UNROLL_N 열씩 패킹하자마자 커널 → 패킹 데이터가 L1 에 있는 동안 소비. AVX-512 는 6배.

### bf16 행렬 명령 (`matrix-extension-outer-product`)
`kernel/arm64/sbgemm_kernel_8x4_neoversen2_impl.c`: `svbfmmla`. SME2 판 별도.

### DYNAMIC_ARCH (`isa-feature-tiered-kernels`), 작은 행렬 SVE 커널, 스레드 제한 (`thread-oversubscription-guard`).

## 측정
TIMING 빌드: `START_RPCC/STOP_RPCC` 로 innercost(A 패킹)·outercost(B 패킹)·kernelcost 분리 — 패킹 비중 진단에 그대로 쓸 패턴.

## 학습에 쓰는 법
워커 프로세스에서 `OPENBLAS_NUM_THREADS=1`; Arm 서버 bf16 은 BFMMLA 경로 확인.

## 출처
- https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/driver/level3/level3.c
- https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/kernel/arm64/sbgemm_kernel_8x4_neoversen2_impl.c
