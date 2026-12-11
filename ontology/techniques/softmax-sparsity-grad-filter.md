# 역전파에서 softmax 기울기 블록 전체가 filter_eps 미만이면 그 블록 matmul 을 건너뛰기 (`softmax-sparsity-grad-filter`)

- 분류: `sparsity`
- 병목: `compute-bound`, `tensor-core-underuse`
- 사용 저장소: 1개

## 사례

### [apple-aiml-research/ml-cross-entropy](../../analyses/apple-aiml-research__ml-cross-entropy.md)

- 근거: [cut_cross_entropy/cce_backward.py · _block_is_filtered / _cce_backward_kernel](https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/cce_backward.py)
- 학습에 쓰는 법: 대부분 확률이 0 에 가까운 큰 어휘 softmax 기울기에서 쓸모없는 블록 연산을 생략
- 함정: 사전학습엔 분류기 기울기 필터를 끈 cce_kahan_full_c 권장(느리지만 정확)
- 함정: 정확성 확인용으로 필터 없는 cce_exact 를 기준점으로 둠

```
d_accum = tl.exp(accum - lse[:, None])
d_accum += tl.where(is_target, -1.0, 0.0)
if (FILTER_E_GRAD and COMPUTE_DE) and (FILTER_C_GRAD and COMPUTE_DC):
    if _block_is_filtered(tl.abs(d_accum), filter_eps):
        return
```

