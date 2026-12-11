# 텐서별 FP32 스케일 — 활성은 직전 스텝 amax(에필로그 atomic_max로 기록), 입력·기울기는 정적 2의 거듭제곱, 가중치는 12% 여유 (`fp8-delayed-scaling`)

- 분류: `low-precision-training`
- 병목: `compute-bound`, `memory-bandwidth`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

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

