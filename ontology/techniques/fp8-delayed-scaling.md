# 텐서별 amax 이력(기본 1024)을 굴려 max/most_recent 로 다음 스텝 스케일 결정 — scale = (FP8_MAX/amax)/2^margin, 모든 텐서를 커널 1회(bulk)로 갱신 (`fp8-delayed-scaling`)

- 분류: `low-precision-training`
- 병목: `compute-bound`, `launch-overhead`, `memory-bandwidth`, `numerical-drift`
- 사용 저장소: 3개

다른 이름: torchao Float8 Linear(tensorwise/rowwise 스케일) 로 nn.Linear GEMM을 FP8 / 텐서별 FP32 스케일 — 활성은 직전 스텝 amax(에필로그 atomic_max로 기록), 입력·기울기는 정적 2의 거듭제곱, 가중치는 12% 여유 / 텐서별 amax 이력(기본 1024)을 굴려 max/most_recent 로 다음 스텝 스케일 결정 — scale = (FP8_MAX/amax)/2^margin, 모든 텐서를 커널 1회(bulk)로 갱신

## 사례

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [track_1_short/perf/kernels/mlp.py · linear_relu_square_kernel / WEIGHT_SCALE_HEADROOM](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/mlp.py)
- 학습에 쓰는 법: H100급에서 MLP·QKV GEMM을 FP8로. 정방향은 e4m3, 역방향 기울기는 e5m2.
- 함정: e4m3fn 오버플로는 inf가 아니라 NaN — FP8 캐스트 전 반드시 clamp(448/57344).
- 함정: 기울기 GEMM은 use_fast_accum=False(아니면 NaN).

```
q0 = tl.minimum(c0_post.to(tl.float32) * inv_post_scale, 448.0).to(tl.float8e4nv)
...
tl.atomic_max(post_amax_ptr, tile_max)
q0 = tl.maximum(tl.minimum(c0f * inv_dpre_scale, 57344.0), -57344.0).to(tl.float8e5)
```

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- 근거: [transformer_engine/common/recipe/__init__.py · DelayedScaling](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/recipe/__init__.py), [transformer_engine/common/recipe/delayed_scaling.cu · amax_and_scale_update_impl::kernel_bulk](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/recipe/delayed_scaling.cu)
- 학습에 쓰는 법: FP8 학습 기본형. 스텝 내 동기화 없이 이전 스텝 통계로 스케일을 정해 GPU 를 멈추지 않는다
- 함정: HYBRID 형식 = 순전파 E4M3(max 448), 역전파 E5M2 — 기울기는 범위가 더 필요
- 함정: 커널 파라미터를 상수 메모리 한도(32KB, 구버전 4KB)에 맞춰 텐서 묶음 단위로 나눠 발사
- 함정: amax 가 너무 작아 scale 이 inf 가 되면 FP32 최대값으로 고정

```
// Roll amax history
a = (i < length - 1) ? amax_history[(i + 1) * stride] : last_amax;
__syncthreads();  // In case roll is in-place
updated_amax_history[i * stride] = (i > 0) ? a : 0;
// When the amax is too tiny that the scale becoming infinite in FP32, we set the scale to the max value of FP32.
```

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- 근거: [docs/benchmarks/llama3_h100_202412_torchtitan.md · Table 1 (FSDP + torch.compile + Float8)](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/docs/benchmarks/llama3_h100_202412_torchtitan.md)
- 효과: claim: 6,667 → 8,532 TPS/GPU (+28%); source: docs/benchmarks/llama3_h100_202412_torchtitan.md; conditions: Llama 3.1 8B, 8xH100, compile 켬
- 학습에 쓰는 법: H100 이상에서 Linear가 지배하는 모델은 compile과 함께 FP8.
- 함정: rowwise는 정확도는 좋지만 AsyncTP와의 이득이 작다(1.04~1.06x).

