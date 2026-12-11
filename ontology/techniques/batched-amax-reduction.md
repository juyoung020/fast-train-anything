# 모든 FP8 텐서의 amax 를 전역 버퍼에 모아 torch.cat 후 all-reduce(MAX) 1회 + 융합 amax·scale 갱신 커널 1회 (`batched-amax-reduction`)

- 분류: `thread-sync-reduction`
- 병목: `communication`, `host-sync`, `launch-overhead`
- 사용 저장소: 1개

## 사례

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- 근거: [transformer_engine/pytorch/quantization.py · FP8GlobalStateManager.reduce_and_update_fp8_tensors](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/pytorch/quantization.py)
- 학습에 쓰는 법: 층마다 작은 all-reduce·작은 커널을 내는 통계 동기화(정규화 통계·amax·보상 정규화)는 한 버퍼로 묶어 1회로
- 함정: reduce_amax=True 면 한 autocast 안에서 같은 모듈을 두 번 호출하면 안 됨
- 함정: amax_compute_algo 를 사용자 함수로 주면 융합 경로 대신 느린 비융합 경로(NVTE_UNFUSED_FP8_UPDATE)

```
contiguous_amax = torch.cat(amax_buffer)
cls.reduce_tensor_across_group_op_max(contiguous_amax, group)
tex.fused_amax_and_scale_update_after_reduction(
    contiguous_amax, qstate.global_amax_history_buffer[buffer_key],
    qstate.global_scale_buffer[buffer_key], recipe.amax_compute_algo, ...)
```

