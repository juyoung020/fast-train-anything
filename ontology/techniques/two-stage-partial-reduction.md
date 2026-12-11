# 기울기 열 합을 GROUP_SIZE_M 개 부분 버퍼에 잠금(atomic_cas)으로 누적 후 2단계 커널로 최종 합 (`two-stage-partial-reduction`)

- 분류: `kernel-structure`
- 병목: `communication`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [python/tutorials/05-layer-norm.py · _layer_norm_bwd_dx_fused / _layer_norm_bwd_dwdb](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/05-layer-norm.py)
- 학습에 쓰는 법: 배치 축으로 파라미터 기울기를 모을 때 전역 atomic 경합 대신 그룹 부분합 + 최종 리덕션
- 함정: 잠금 순서가 비결정적이라 FP 합 순서가 실행마다 달라짐(비트 재현성 깨짐)

```
lock_id = row % GROUP_SIZE_M
while tl.atomic_cas(Lock, 0, 1) == 1: pass
... partial_dw += tl.load(DW) ...
tl.atomic_xchg(Lock, 0)
```

