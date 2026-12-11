# modular/modular — Mojo / MAX 커널

커밋 `f15175c6a84bc36b2b1946131084757be87c7980`. `max/kernels/src/linalg/matmul` 일부만.

## 기법
1. **comptime 언롤 NEON 마이크로커널** (`register-blocked-microkernel`) — `cpu/neon.mojo::_accumulate_lane`: A 행 벡터 적재 → 레인별 FMA, B 포장 버퍼 simd 적재.
2. **컴파일 시간 레이아웃 assert** (`compile-time-dims`).
3. **다단 cp.async + ldmatrix 스위즐** (`multistage-async-copy-pipeline`) — `_multistage_gemm_gpu.mojo::multistage_mma`.
4. **누산기를 다음 MMA 입력으로** (`accumulator-as-next-mma-operand`) — `_pack_c_frags_as_a_frags`: 16x8 fp32 조각 → 16x16 half A 조각.
5. **가중치 전용 FP4, 소비 시 역양자화** (`weight-only-dequant-on-load`) — `apple/FP4_DESIGN.md`: M5 MMA 가 FP4 미지원 → W4A16, 레지스터 또는 K-strip 공유메모리에서 풀기. 처리량 손해, 상주 이득. 밀집 경로와 비트 동일(`reference-parity-test`).

## 학습에 쓰는 법
2층 MLP 정책을 한 커널로: 첫 GEMM 누산기를 레지스터에서 두 번째 GEMM 입력으로. 최적화 검증은 기존 경로와 비트 동일 목표.

## 출처
- https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/cpu/neon.mojo
- https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo
- https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/gpu/apple/FP4_DESIGN.md
