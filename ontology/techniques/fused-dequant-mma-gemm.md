# 역양자화를 별도 커널로 풀지 않고 matmul(과 뒤따르는 원소별 연산)의 입력 적재 단계에 융합하는 컴파일러 패스 (`fused-dequant-mma-gemm`)

- 분류: `tensor-cores`
- 병목: `memory-bandwidth`, `memory-roundtrip`, `tensor-core-underuse`
- 사용 저장소: 3개

다른 이름: 4비트 가중치를 공유메모리 타일 적재 중에 역양자화, ldmatrix + mma.sync m16n8k16 이중 버퍼 GEMM / 양자화 Matmul 퍼즐 — 적재 직후 블록 안에서 역양자화하고 곱하기 / 역양자화를 별도 커널로 풀지 않고 matmul(과 뒤따르는 원소별 연산)의 입력 적재 단계에 융합하는 컴파일러 패스

## 사례

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- 근거: [csrc/gemm_4bit_sm80.cu · gemm_4bit_sm80_m16n8k16](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/gemm_4bit_sm80.cu), [csrc/gemm_4bit_sm80.cu · launch_tile](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/gemm_4bit_sm80.cu)
- 학습에 쓰는 법: 양자화 기반 순전파에서 bf16 가중치 전체를 메모리에 풀지 않고 타일 단위로만 풀어 대역폭을 1/4 로
- 함정: 가중치는 한 번만 읽으므로 ld.global.cs(스트리밍, 캐시 오염 방지)
- 함정: 타일 크기(MT 32/64/128)를 SM 수 대비 웨이브 수·HBM 여부·K/N 비로 고르는 휴리스틱을 A10·A100·RTX Pro 6000 에서 보정

```
// +8 padding: 16-byte row alignment, limits bank conflicts to 4-way for both
// K_CHUNK=64 (stride=72, gcd(36,32)=4) and K_CHUNK=128 (stride=136, gcd(68,32)=4).
"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
"ld.global.cs.v4.u32 {%0,%1,%2,%3},   [%16];\n"
for (int k_iter = 0; k_iter < k_iters; k_iter++) {
    if (k_iter + 1 < k_iters) load_tile(k_iter + 1, next_buf);
    compute(cur_buf);
```

### [mlc-ai/mlc-llm](../../analyses/mlc-ai__mlc-llm.md)

- 근거: [python/mlc_llm/compiler_pass/fuse_dequantize_matmul_ewise.py · FuseDequantizeMatmulEwise](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/fuse_dequantize_matmul_ewise.py), [python/mlc_llm/compiler_pass/pipeline.py · FuseFTDequantizeEpilogue, FuseDequantizeTranspose, FuseDequantizeTake](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/pipeline.py)
- 학습에 쓰는 법: 양자화 정책 추론에서 fp16 가중치를 전역 메모리에 다시 쓰지 않게 역양자화를 GEMM 적재에 붙인다
- 함정: 임베딩 take·transpose 처럼 matmul 이 아닌 소비자도 따로 패스가 필요(FuseDequantizeTake/Transpose)

```
"""A compiler pass that fuses dequantize + matmul + elementwise."""
```

### [srush/Triton-Puzzles](../../analyses/srush__Triton-Puzzles.md)

- 근거: [Triton-Puzzles.ipynb · Puzzle 12: Quantized Matrix Mult](https://github.com/srush/Triton-Puzzles/blob/4d794abed02292081500ebf4b1e35cd5fc5fb019/Triton-Puzzles.ipynb)
- 학습에 쓰는 법: 저비트 가중치 정책 추론에서 HBM 트래픽 감소

