# ARM-software/kleidiai

## 개요
Arm 공식 AI 마이크로커널(.c/.h 한 쌍, 의존성 없음, 상태 없음). llama.cpp·XNNPACK·PyTorch 가 사용. 주력은 int4 가중치 × 동적 int8 활성 GEMM.

## 기법
### int4 니블 풀기 (`int4-nibble-shift-unpack`)
`kai_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod.c`:
```asm
movi v5.16b, #0xf0
shl  v24.16b, v0.16b, #0x4      // 하위 니블 → 상위 4비트 (값×16, 부호 유지)
and  v0.16b, v0.16b, v5.16b     // 상위 니블 그대로 (값×16)
sdot v4.4s, v24.16b, v28.16b
```
부호 확장(sshr) 없이 ×16 된 int8 로 바로 sdot, 1/16 은 float 스케일에 흡수 — 니블당 명령 1개.

### dot/행렬 명령 (`int8-dot-instructions`, `matrix-extension-outer-product`)
변형 이름 = `qai8dxp{mr}x{kr}_qsi4cxp{nr}x{kr}_{타일}_{ISA}` (neon_dotprod, sve_i8mm, sme2_mopa/sdot). kai_mr/nr/kr/sr 상수.

### 양자화+패킹 융합 (`quantize-during-pack`), 가중치 사전 패킹 (`offline-weight-repack`)
LHS 는 행별 동적 양자화를 패킹과 한 통과로. RHS 는 열 합·스케일·바이어스를 붙여 zero-point 보정을 커널 안에서.

### 상태 없는 타일 API (`stateless-tile-ukernel-api`)
출력 일부만 처리 → 호출자 스레드 풀에 얹음(라이브러리 내부 풀 없음 = 과다구독 없음).

## 함정
SME 커널은 이미 ZA 를 쓰는 호출 사슬 안에선 불가. kr/sr 이 패킹 형식과 짝.

## 출처
- https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod.c
- https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/README.md
