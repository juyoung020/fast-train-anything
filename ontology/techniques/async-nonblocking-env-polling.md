# 원격 환경을 비차단으로 폴링해 준비된 환경만 처리, 모두 미준비면 짧게 sleep (`async-nonblocking-env-polling`)

- 분류: `async-pipelining`
- 병목: `load-imbalance`, `straggler`
- 사용 저장소: 1개

## 사례

### [tensorforce/tensorforce](../../analyses/tensorforce__tensorforce.md)

- 근거: [tensorforce/execution/runner.py · receive_execute() 가 None 이면 continue; no_environment_ready 시 time.sleep(num_sleep_secs=0.001)](https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/execution/runner.py)
- 학습에 쓰는 법: 스텝 시간이 다른 원격 시뮬(CFD 등)에서 느린 환경을 기다리지 않고 준비된 것부터 진행한다.
- 함정: sleep 폴링은 지연 1 ms 단위 — 매우 빠른 환경에서는 오버헤드

```
observation = self.environments[n].receive_execute()
if observation is None:
    self.terminals[n] = self.prev_terminals[n]
    continue
```

