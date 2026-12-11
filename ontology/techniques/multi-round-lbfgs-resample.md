# L-BFGS 예산을 여러 라운드로 쪼개 라운드마다 배치 재표집·이력 초기화 (`multi-round-lbfgs-resample`)

- 분류: `gradient-based`
- 병목: `iteration-count`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- 근거: [pinneapple_neural/trainer/lbfgs_finetune.py · multi_round_lbfgs](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/lbfgs_finetune.py)
- 학습에 쓰는 법: 2차 마무리 단계는 라운드마다 새 배치로, 곡률 버퍼 메모리를 한 라운드분으로 제한.
- 함정: 고정 배치 L-BFGS는 그 표본의 잡음에 과적합

```
a single 600-iteration/large-batch L-BFGS phase thrashed memory for days with zero
usable progress, traced to history_size=50's curvature-pair buffer never resetting
```

