# GradScaler 스케일 감소로 건너뛴 스텝 감지(첫 스텝 전 get_scale 은 동기화 없음) (`grad-scaler-skip-detect-no-sync`)

- 분류: `low-precision-training`
- 병목: `host-sync`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Denys88/rl_games](../../analyses/Denys88__rl_games.md)

- 근거: [rl_games/common/a2c_common.py · self.step_skipped = scale < self._last_scale](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/common/a2c_common.py)
- 학습에 쓰는 법: fp16 학습에서 inf 로 건너뛴 업데이트를 스케줄에 반영하지 않게
- 함정: 건너뛴 스텝에서는 LR 스케줄러·KL 적응을 진행하지 않음

```
scale = self.scaler.get_scale()
self.step_skipped = scale < self._last_scale
```

