# inject_hyperparams — lr·b2 등 실수 하이퍼파라미터를 옵티마이저 상태 배열로 옮겨 jit 재컴파일 없이 학습 중 변경 (`device-tensor-hyperparams`)

- 분류: `jit-compilation`
- 병목: `host-sync`, `recompilation`
- 사용 저장소: 2개

다른 이름: inject_hyperparams — lr·b2 등 실수 하이퍼파라미터를 옵티마이저 상태 배열로 옮겨 jit 재컴파일 없이 학습 중 변경(정수·bool 은 static) / lr·step 카운터를 장치 텐서로 두어 스케줄러가 제자리 갱신, 그래프 재생이 최신 값을 읽게

## 사례

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- 근거: [optax/schedules/_inject.py · inject_hyperparams](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/schedules/_inject.py), [optax/schedules/_inject.py · _is_static_hyperparam](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/schedules/_inject.py)
- 학습에 쓰는 법: 핫 리로드로 lr 을 바꿀 때 상태 dict 값만 교체.
- 함정: 정수 인자(예: ns_steps)는 static 으로 남아 바꾸면 재컴파일

### [microsoft/dion](../../analyses/microsoft__dion.md)

- 근거: [dion/cuda_graph.py · CudaGraphOptimizer._sync_host_hyperparams](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/cuda_graph.py), [dion/scalar_opts.py · adamw_update_foreach](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/scalar_opts.py)
- 학습에 쓰는 법: lr 스케줄이 있는 학습 루프를 CUDA Graph·torch.compile 로 묶을 때 재컴파일·재캡처 없이 값만 바꾼다.
- 함정: _fused_adamw_ 의 weight_decay 는 모든 overload 에서 float — 텐서 wd 는 별도 _foreach_mul_ 패스(반올림 1회 추가)

```
torch._foreach_add_(state_steps, 1)        # bias correction step 도 장치에서 증가
torch._fused_adamw_(X, ..., lr=lr_tensor, ...)  # tensor_lr overload
```

