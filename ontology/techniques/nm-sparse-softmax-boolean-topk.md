# 4개 중 상위 N 개 선택을 정수 변환 없이 6번 비교와 불리언 다수결로 레지스터 안에서 계산(N:M 어텐션 희소) (`nm-sparse-softmax-boolean-topk`)

- 분류: `sparsity`
- 병목: `compute-bound`
- 사용 저장소: 1개

## 사례

### [NVIDIA/Model-Optimizer](../../analyses/NVIDIA__Model-Optimizer.md)

- 근거: [modelopt/torch/kernels/sparsity/attention/skip_softmax_helpers.py · _sparse_nm_masks_m4](https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/kernels/sparsity/attention/skip_softmax_helpers.py)
- 학습에 쓰는 법: 정렬 없이 작은 그룹 top-k 마스크가 필요한 커널(희소 어텐션·MoE 라우팅 소그룹)에 그대로 쓰는 분기 없는 선택망
- 함정: M=8 은 tl.sort 임계값 방식이라 동점이면 N 개보다 많이 남을 수 있음
- 함정: >= 비교로 동점은 낮은 인덱스가 이김 — 항상 정확히 N 개 보장

```
c01 = x0 >= x1; c02 = x0 >= x2; c03 = x0 >= x3; c12 = x1 >= x2; ...
elif N == 2:  # majority: must beat at least 2 of 3
    m0 = (c01 & c02) | (c01 & c03) | (c02 & c03)
```

