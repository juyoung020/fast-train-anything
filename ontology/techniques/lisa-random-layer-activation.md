# LISA — 일정 스텝마다 무작위 n 개 층만 requires_grad 로 켜 전체 파라미터 학습의 옵티마이저 상태·기울기 메모리를 일부 층으로 제한 (`lisa-random-layer-activation`)

- 분류: `memory-saving`
- 병목: `memory-capacity`, `optimizer-state-memory`
- 사용 저장소: 1개

## 사례

### [modelscope/ms-swift](../../analyses/modelscope__ms-swift.md)

- 근거: [swift/callbacks/lisa.py · LISACallback.switch_active_layers](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/callbacks/lisa.py)
- 학습에 쓰는 법: 전체 파라미터 파인튜닝을 LoRA 수준 메모리로 근사할 때
- 함정: 옵티마이저가 전체 파라미터로 만들어져 있으면 상태 메모리가 실제로 줄지 않음 — 활성 층 기준 상태 생성이 전제
- 함정: 층을 바꿀 때 이전 층의 모멘트를 버리거나 유지할지에 따라 수렴이 달라짐

```
self.freeze_all_layers()
self.active_layers_indices = np.random.choice(range(self.total_layers), self.n_layers, replace=False)
for idx in self.active_layers_indices:
    for param in layers[idx].parameters():
        param.requires_grad = True
```

