# 관측별 update_interval·delay·buffer_size 로 하위 스텝 중 필요한 시점에만 관측 계산 (`per-observable-update-interval`)

- 분류: `training-loop`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [google-deepmind/dm_control](../../analyses/google-deepmind__dm_control.md)

- 근거: [dm_control/composer/observation/updater.py · _EnabledObservable / Updater (update_schedule deque)](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/composer/observation/updater.py), [dm_control/composer/environment.py · Environment.step (_observation_updater.update)](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/composer/environment.py)
- 학습에 쓰는 법: 센서 지연·저주기 센서 모사와 동시에 불필요한 관측 계산 생략

```
DEFAULT_BUFFER_SIZE = 1
DEFAULT_UPDATE_INTERVAL = 1
DEFAULT_DELAY = 0
```

