# google/XNNPACK

## 개요
모바일·서버 CPU 추론 백엔드(TFLite, ExecuTorch, MediaPipe). 마이크로커널 대량 생성 + 코어별 손 스케줄 어셈블리 + 간접 버퍼 합성곱.

## 기법
### A53 인오더 스케줄 (`microarch-tuned-kernel-variants`)
`src/f32-gemm/4x8-aarch64-neonfma-cortex-a53.S.in`:
```asm
LDR   d3, [x3], 8          // a0 (64비트)
INS   v19.d[1], x4         // b 상위 절반을 정수 레지스터에서 끼움
FMLA  v20.4s, v16.4s, v0.s[0]
LDR   x4, [x9], 8
```
128비트 로드를 64비트 LDR + INS 로 쪼개 FMLA 와 짝지어 이중 발행. mr<4 는 CSEL 로 행 포인터를 겹쳐 분기 없이.

### HMP 커널 선택 (`isa-feature-tiered-kernels`) — `src/configs/gemm-config.c`, big/little 코어별 표.
### 간접 버퍼 합성곱 (`indirection-buffer-conv`) — `src/indirection.c`, 패딩은 zero 버퍼 포인터.
### 가중치 사전 패킹 (`offline-weight-repack`), 템플릿 생성 (`generated-simd-kernel`), PRFM prefetch.

## 학습에 쓰는 법
롤아웃 정책 사본은 동기화 때 한 번만 패킹; CPU 이미지 인코더는 im2col 대신 간접 버퍼; 엣지 보드는 코어 종류별 측정.

## 출처
- https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/f32-gemm/4x8-aarch64-neonfma-cortex-a53.S.in
- https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/configs/gemm-config.c
- https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/indirection.c
