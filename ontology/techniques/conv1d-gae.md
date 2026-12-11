# γλ 기하급수 필터를 만들어 TD 오차 시퀀스에 conv1d 로 GAE 계산(궤적 분할·패딩, 임계값 아래 항 절단) (`conv1d-gae`)

- 분류: `vectorization`
- 병목: `launch-overhead`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [pytorch/rl](../../analyses/pytorch__rl.md)

- 근거: [torchrl/objectives/value/functional.py · _fast_vec_gae (_geom_series_like, _custom_conv1d, _split_and_pad_sequence)](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/objectives/value/functional.py), [torchrl/objectives/value/utils.py · _custom_conv1d](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/objectives/value/utils.py)
- 학습에 쓰는 법: 커스텀 커널 없이 PyTorch 기본 연산만으로 GAE 루프를 없앨 때
- 함정: 연산량 O(T·필터 길이) — 긴 지평선·γλ≈1 이면 순차 스캔 커널(PufferLib·rl_games)이 더 쌈(추정)
- 함정: done 으로 궤적을 잘라 패딩하므로 마스크 인덱싱(advantage[mask]) 단계에서 동기화 가능

```
td0 = reward + not_terminated * gamma * next_state_value - state_value
td0_flat, mask = _split_and_pad_sequence(td0, num_per_traj, return_mask=True)
gammalmbdas = _geom_series_like(td0_flat[0], gammalmbda, thr=thr)
advantage = _custom_conv1d(td0_flat.unsqueeze(1), gammalmbdas)
```

