# lr·step 카운터를 장치 텐서로 두어 스케줄러가 제자리 갱신, 그래프 재생이 최신 값을 읽게 (`device-tensor-hyperparams`)

- 분류: `launch-sync`
- 병목: `host-sync`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [microsoft/dion](../../analyses/microsoft__dion.md)

- 근거: [dion/cuda_graph.py · CudaGraphOptimizer._sync_host_hyperparams](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/cuda_graph.py), [dion/scalar_opts.py · adamw_update_foreach](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/scalar_opts.py)
- 학습에 쓰는 법: lr 스케줄이 있는 학습 루프를 CUDA Graph·torch.compile 로 묶을 때 재컴파일·재캡처 없이 값만 바꾼다.
- 함정: _fused_adamw_ 의 weight_decay 는 모든 overload 에서 float — 텐서 wd 는 별도 _foreach_mul_ 패스(반올림 1회 추가)

```
torch._foreach_add_(state_steps, 1)        # bias correction step 도 장치에서 증가
torch._fused_adamw_(X, ..., lr=lr_tensor, ...)  # tensor_lr overload
```

