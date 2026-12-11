# GAE/TD(λ) 를 궤적 분할·패딩 후 (γλ)^k 필터 conv1d 한 번으로 벡터화 (`conv1d-discounted-return`)

- 분류: `vectorization`
- 병목: `memory-capacity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/rl](../../analyses/pytorch__rl.md)

- 근거: [torchrl/objectives/value/functional.py · _fast_vec_gae](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/objectives/value/functional.py), [torchrl/objectives/value/utils.py · _custom_conv1d](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/objectives/value/utils.py)
- 학습에 쓰는 법: GAE 의 역방향 파이썬 루프(T 회)를 GPU 상의 1D 합성곱 하나로 바꿔 롤아웃 후처리를 가속한다.
- 함정: 필터를 (γλ)^k < 1e-7 에서 잘라 길이를 줄임(_geom_series_like) - compile 모드에서는 자르지 않음
- 함정: [B,T,T] 큰 텐서를 만드는 이전 vec 구현 대비 메모리 절약(docstring)
- 함정: r.item() 호출이 호스트 동기화(γλ 가 텐서일 때)

```
td0 = reward + not_terminated * gamma * next_state_value - state_value
td0_flat, mask = _split_and_pad_sequence(td0, num_per_traj, return_mask=True)
gammalmbdas = _geom_series_like(td0_flat[0], gammalmbda, thr=thr)
advantage = _custom_conv1d(td0_flat.unsqueeze(1), gammalmbdas)
```

