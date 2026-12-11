# Mozilla-Ocho/llamafile (tinyBLAS 부분)

## 개요
LLM 단일 파일 배포 도구. 분석은 `llamafile/tinyblas_cpu.h` 행렬곱에 집중.

## 기법
1. **무패킹 타일 GEMM** (`small-matrix-no-pack-path`): C=AᵀB 를 패킹·malloc 없이, 타일을 `duty=(tiles+nth-1)/nth` 로 스레드 균등 분배.
2. **타일 모양 재귀 선택** (`register-blocked-microkernel`):
```cpp
switch ((MIN(m - m0, 5) << 4) | MIN(n - n0, 5)) {
case 0x55: gemm<5, 5>(m0, m, n0, n); break;
case 0x22 ...: gemm<2, 2>(m0, m, n0, n); break;
```
레지스터 32개/16개 판 별도.
3. **룰러 함수 계층 합산** (`pairwise-chunked-accumulation`): CHUNK 부분합 스택 + `bsr(step & -step)` 병합 → 오차 O(log k), 연산량 동일.
4. **Kahan 보상** (`compensated-state-accumulation`): `madder`.
5. **CPUID 디스패치** (`isa-feature-tiered-kernels`): `llamafile/sgemm.cpp`.

## 학습에 쓰는 법
bf16/fp16 긴 합(큰 k, 긴 리턴 합) 은 블록 부분합 + 트리 병합으로 정밀도 확보.

## 출처
- https://github.com/Mozilla-Ocho/llamafile/blob/389ca81d4bdd5bfe0f2be86dfae3a05cb7606cff/llamafile/tinyblas_cpu.h
- https://github.com/Mozilla-Ocho/llamafile/blob/389ca81d4bdd5bfe0f2be86dfae3a05cb7606cff/llamafile/sgemm.cpp
- https://justine.lol/matmul/
