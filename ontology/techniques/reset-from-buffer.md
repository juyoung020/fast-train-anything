# 대리 환경 리셋 초기상태를 실제 데이터 버퍼에서 무작위 추출 (`reset-from-buffer`)

- 분류: `training-loop`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nzolman/sindy-rl](../../analyses/nzolman__sindy-rl.md)

- 근거: [sindy_rl/env.py · BaseSurrogateEnv.reset (reset_from_buffer)](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/env.py)
- 학습에 쓰는 법: 대리 모델 롤아웃을 실제로 방문한 상태에서 시작해 모델 외삽 구간을 피한다.
- 함정: 버퍼 분포 밖 상태는 대리 모델이 신뢰 불가 — 데이터 분포 안에서 시작하게 하는 장치

```
buffer_obs = np.concatenate(self.buffer_dict['x'])
buffer_idx = np.random.choice(len(buffer_obs))
self.obs = buffer_obs[buffer_idx]
```

