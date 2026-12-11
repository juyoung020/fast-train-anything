# CUDA 그래프 학습 중 gc.disable, 에폭 사이에만 gc.collect (`manual-gc-between-epochs`)

- 분류: `training-loop`
- 병목: `python-overhead`, `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [meco-group/campd](../../analyses/meco-group__campd.md)

- 근거: [src/campd/training/base.py · DiffusionTrainer.fit (use_manual_gc)](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py)
- 학습에 쓰는 법: 그래프 재생 루프에서 파이썬 GC 가 불규칙하게 끼어드는 꼬리 지연을 없애기 위해 이터 경계에서만 GC 를 돌린다.
- 함정: finally 에서 gc.enable 복구 필수

```
use_manual_gc = self.config.cuda_graph.enabled
if use_manual_gc:
    gc.disable()
...
# Run GC in the gap between epochs (no CUDA graph in flight)
if use_manual_gc:
    gc.collect()
```

