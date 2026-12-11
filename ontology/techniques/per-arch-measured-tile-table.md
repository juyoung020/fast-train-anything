# 장치 등급(g/p 소형, d 대형)·전치 형태·dtype·문제 크기별 GEMM 타일(bm,bn,bk,wm,wn) 표 (`per-arch-measured-tile-table`)

- 분류: `autotuning`
- 병목: `cache-miss`, `low-occupancy`, `register-pressure`
- 사용 저장소: 3개

다른 이름: GPU 세대(compute capability)별 실측 블록 크기·워프 수 표 / GPU 세대별(Ampere·Blackwell·RDNA·CDNA·Pascal) 양자화 형식×열 수 별 스레드·occupancy·타일·stream-k 설정 표 / 장치 등급(g/p 소형, d 대형)·전치 형태·dtype·문제 크기별 GEMM 타일(bm,bn,bk,wm,wn) 표

## 사례

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- 근거: [ggml/src/ggml-cuda/mmq-config-ampere.cuh · CASE(GGML_TYPE_..., nthreads, occupancy, I, J, sram_layout, K_vram, stream_k, fallback)](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/mmq-config-ampere.cuh), [ggml/src/ggml-cuda/mmq.cuh · ggml_cuda_mmq_get_config](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/mmq.cuh)
- 학습에 쓰는 법: 커널 설정을 세대별 실측 표로 두고 런타임에 cc 로 고른다
- 함정: 표 항목이 수백 개라 새 형식·새 GPU 마다 측정·추가가 필요

```
CASE(GGML_TYPE_Q2_0, 256, 1, 128,  64, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, false);
```

### [ml-explore/mlx](../../analyses/ml-explore__mlx.md)

- 근거: [mlx/backend/metal/matmul.cpp · GEMM_TPARAM_MACRO](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/matmul.cpp)
- 학습에 쓰는 법: 학습 GEMM 타일을 장치·형상 범주별 실측 표로 두고 실행 시 고른다
- 함정: 표는 손 튜닝 — 새 장치 세대가 나오면 다시 재야 함

```
} else if (devc == 'd') { /* Large device */
  if ((size_t)batch_size_out * M * N >= 1ul << 20) { /* large matmul */
    if (out.dtype() != float32) {
      if (2 * std::max(M, N) > K) { bm = 64; bn = 64; bk = 16; wm = 1; wn = 2; }
      else if (!transpose_a && transpose_b) { bm = 64; bn = 32; bk = 32; wm = 2; wn = 2; }
```

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- 근거: [unsloth/kernels/cross_entropy_loss.py · _CHUNKED_FORWARD_CONFIGS](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/cross_entropy_loss.py), [unsloth/kernels/cross_entropy_loss.py · _chunked_evict_at](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/cross_entropy_loss.py)
- 학습에 쓰는 법: 런타임 autotune 대신 세대별 측정표를 lru_cache 로 고정해 첫 스텝 튜닝 지연과 비결정성을 없앤다
- 함정: evict_first 캐시 힌트는 T4·A100 에 이득, H100·B200 에는 손해 — 세대마다 다시 재야 함

```
_CHUNKED_FORWARD_CONFIGS = {
    (7, 5): (16384, 8, None),
    (8, 0): (16384, 8, 163840),
    (10, 0): (8192, 4, None),
    (12, 0): (8192, 4, None),
}
# Read-once chunks: evict_first helps T4 / L4 / A100, hurts H100 and B200
```

