# 모델이 안 바뀌면 에피소드마다 MJCF 재컴파일을 건너뜀(recompile_mjcf_every_episode=False) (`skip-recompile-when-unchanged`)

- 분류: `training-loop`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [google-deepmind/dm_control](../../analyses/google-deepmind__dm_control.md)

- 근거: [dm_control/composer/environment.py · Environment.__init__ (recompile_mjcf_every_episode), _recompile_physics](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/composer/environment.py)
- 학습에 쓰는 법: 리셋 비용이 큰 환경은 구조가 그대로일 때 상태만 리셋하고 모델 재구성은 생략
- 함정: 기본값 True — 모델 무작위화(형상 변화)가 있으면 False 로 하면 안 됨

```
recompile_mjcf_every_episode: If True will recompile the mjcf model
  between episodes. ... This allows a speedup if no changes are made to the model.
```

