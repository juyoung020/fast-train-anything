# 선택적 AMP(autocast+GradScaler), 스케일러 상태로 클리핑 전 unscale (`amp-gradscaler-optional`)

- 분류: `precision`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [meco-group/campd](../../analyses/meco-group__campd.md)

- 근거: [src/campd/training/base.py · TrainerCfg.use_amp / _maybe_clip_grad](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py)
- 학습에 쓰는 법: 큰 정책망 학습에서 AMP 를 켤 때 클리핑 전 unscale 순서를 지킨다.
- 함정: 스케일된 기울기로 클리핑하면 안 되므로 unscale_ 먼저

