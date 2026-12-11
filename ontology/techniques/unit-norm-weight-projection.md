# FlashSAC — 옵티마이저 스텝 뒤 선형층 행을 단위 노름으로, 정규화층 가중치를 √d 로 재투영 (`unit-norm-weight-projection`)

- 분류: `optimizer-design`
- 병목: `numerical-drift`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Denys88/rl_games](../../analyses/Denys88__rl_games.md)

- 근거: [rl_games/algos_torch/flash_sac_network.py · project_weights, _unit_rows_, _scale_to_sqrt_dim_](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/algos_torch/flash_sac_network.py)
- 학습에 쓰는 법: 큰 배치·높은 업데이트 비율 SAC 에서 가중치 노름 폭주를 막아 큰 학습률 사용

```
def _unit_rows_(weight):
    weight.copy_(F.normalize(weight, dim=-1, eps=_EPS))
```

