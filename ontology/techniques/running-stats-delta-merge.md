# 관측 정규화 통계를 랭크 간 '지난 병합 이후 모멘트 델타' 만 all_reduce 로 합산(FP64 버퍼) (`running-stats-delta-merge`)

- 분류: `multi-device`
- 병목: `communication`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Denys88/rl_games](../../analyses/Denys88__rl_games.md)

- 근거: [rl_games/common/a2c_common.py · merge_rank_stats, broadcast_rank_stats](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/common/a2c_common.py), [rl_games/algos_torch/running_mean_std.py · RunningMeanStd (float64 buffers)](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/algos_torch/running_mean_std.py)
- 학습에 쓰는 법: 다중 GPU PPO 에서 정규화기를 동기화할 때 델타 병합을 쓴다
- 함정: 전체 누계를 매번 합치면 공유 이력이 중복 가중되어 count 가 기하급수 증가 → 정규화가 얼어붙음(주석)
- 함정: (var+mean²)·count 복원은 상쇄 위험 — FP64 필요

```
deltas = [c - p for c, p in zip(cur, prev)]
for t in deltas: all_reduce(t)
m.running_var.copy_((weighted_sq / n - m.running_mean ** 2).clamp_(min=1e-8))
```

