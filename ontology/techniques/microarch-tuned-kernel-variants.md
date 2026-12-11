# 튜닝은 1비트(Generic / A55ish) — 아웃오브오더 코어는 미세 스케줄에 둔감하므로 인오더 대표 코어 하나만 별도 튜닝 (`microarch-tuned-kernel-variants`)

- 분류: `autotuning`
- 병목: `developer-time`, `instruction-throughput`, `latency-bound`
- 사용 저장소: 3개

다른 이름: 인오더 Cortex-A53 용 어셈블리 — 128비트 로드를 64비트 LDR + INS 로 쪼개 FMLA 와 이중 발행, 블록마다 '로드 1 + INS 1 + FMLA 2~3' 패턴 / 커널마다 코어 모델별 성능 파라미터(A55r1 2.986, A53 1.43, A73 2.56, A510 3.88, V1 13.43 MAC/cycle) 와 a55 전용 어셈블리 판 / 튜닝은 1비트(Generic / A55ish) — 아웃오브오더 코어는 미세 스케줄에 둔감하므로 인오더 대표 코어 하나만 별도 튜닝

## 사례

### [ARM-software/ComputeLibrary](../../analyses/ARM-software__ComputeLibrary.md)

- 근거: [src/core/NEON/kernels/arm_gemm/kernels/a64_hybrid_fp32_mla_6x16.hpp · get_performance_parameters](https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/kernels/a64_hybrid_fp32_mla_6x16.hpp), [src/core/NEON/kernels/arm_gemm/kernels/a64_hybrid_fp32_mla_6x16/a55.cpp · A55 전용 판](https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/kernels/a64_hybrid_fp32_mla_6x16/a55.cpp)
- 학습에 쓰는 법: 장비별 실측 처리량 표를 커널 선택기에 넣음

```
case CPUModel::A55r1: return { 2.986 };
case CPUModel::A53:   return { 1.43 };
case CPUModel::V1:    return { 13.43 };
```

### [google/XNNPACK](../../analyses/google__XNNPACK.md)

- 근거: [src/f32-gemm/4x8-aarch64-neonfma-cortex-a53.S.in · Main loop - 4 floats of A (32 FMA + 8 LD64 A + 8 LDR B)](https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/f32-gemm/4x8-aarch64-neonfma-cortex-a53.S.in)
- 학습에 쓰는 법: 엣지 보드(Pi·폰 리틀 코어) 정책 추론은 코어 종류별 커널을 따로 측정해 고름
- 함정: 아웃오브오더 코어에선 이 쪼개기가 오히려 명령 수만 늘림 → ld128 판을 따로 둠
- 함정: mr<4 일 때 CSEL 로 행 포인터를 겹쳐 같은 행을 중복 계산(쓰기도 같은 곳) — 꼬리 분기 없이

```
# BLOCK 0
LDR         d3, [x3], 8                 // a0
INS         v19.d[1], x4                // b from second group
FMLA        v20.4s, v16.4s,  v0.s[0]
LDR         x4, [x9], 8                 // a1
FMLA        v22.4s, v16.4s,  v0.s[2]
FMLA        v24.4s, v16.4s,  v1.s[0]
```

### [google/ruy](../../analyses/google__ruy.md)

- 근거: [ruy/tune.h · Tuning is for now only based on 1 bit: Generic / A55ish](https://github.com/google/ruy/blob/922de128296c181e812eba5a1038898e04b51253/ruy/tune.h)
- 학습에 쓰는 법: 튜닝 변형 수를 최소로 — 인오더 코어만 따로

```
// In practice, each of our asm code paths only needs one bit information to
// decide on tuning: whether the CPU is out-of-order or in-order.
```

