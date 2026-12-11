# 출력이 적은 긴 축소를 두 단계(부분합 → 최종합)로 쪼개 SM을 채움 (`split-reduction-two-stage`)

- 분류: `kernel-structure`
- 병목: `load-imbalance`, `low-occupancy`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_inductor/config.py · split_reductions / triton.cooperative_reductions / split_reductions_as_grid](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py)
- 학습에 쓰는 법: 전체 배치 손실 합·기울기 노름처럼 출력 1개 축소는 2단계 또는 협력 축소로
- 함정: 축소 순서가 바뀌어 결과가 비트 단위로 달라진다(분산·기울기 노름 재현성)
- 함정: half/bf16 분산은 크기에 따라 two-step 과 Welford 를 나눠 씀(use_two_step_variance_threshold 32768) — 학습 기울기가 누산 순서에 민감

```
split_reductions = os.getenv("TORCHINDUCTOR_SPLIT_REDUCTIONS", "1") == "1"
# For small output size reductions uses cross thread-block synchronization to gain more parallelism
cooperative_reductions = (...)
```

