# 시퀀스를 장치에 나눠 각자 h0=0 으로 스캔, 이전 샤드 마지막 h 와 누적곱 prod(a) 로 y 를 사후 보정 (`sequence-sharded-linear-scan-correction`)

- 분류: `multi-device`
- 병목: `algorithmic-complexity`, `communication`
- 사용 저장소: 1개

## 사례

### [google-deepmind/recurrentgemma](../../analyses/google-deepmind__recurrentgemma.md)

- 근거: [recurrentgemma/jax/pallas.py · multi_shard_correction, linear_rnn_shard_corrected_pallas_call](https://github.com/google-deepmind/recurrentgemma/blob/2efa84dac0e68e63547a27a18fa943c98f1c312e/recurrentgemma/jax/pallas.py)
- 학습에 쓰는 법: 긴 시퀀스 RNN/SSM 학습을 시퀀스 병렬로

```
h[shard+1, t] = prod(a[shard+1, :t]) * h[shard, -1] + f(a, x)
```

