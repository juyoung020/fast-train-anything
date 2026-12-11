# 노름 상위 α 비율 행만 골라 직교화·통신하고 나머지는 오차 피드백으로 누적(Dion2) (`submatrix-selection-error-feedback`)

- 분류: `optimizer-design`
- 병목: `communication`, `compute-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [microsoft/dion](../../analyses/microsoft__dion.md)

- 근거: [dion/dion2.py · dion2_pre_orthogonalize](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/dion2.py), [dion/dion2.py · dion2_update_megabatch_async](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/dion2.py)
- 학습에 쓰는 법: 통신·직교화 비용을 fraction(기본 0.25) 비율로 줄인다. 큰 모델일수록 품질 손실이 작다(README).
- 함정: 선택 개수 k 는 고정, 인덱스·값만 바뀜 — 그래서 CUDA Graph 재생 가능
- 함정: ef_decay 는 선택된 행에만 적용

```
k = max(1, int(math.ceil(fraction * num_select)))
_, indices = torch.topk(slice_norms, k_topk, dim=-1, sorted=False)
```

