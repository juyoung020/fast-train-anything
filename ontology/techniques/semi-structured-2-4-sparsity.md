# n:m(2:4) 반구조 희소 마스크를 m열마다 OBS 점수 w²/[H⁻¹]²_ii 최소 n개로 선택 (`semi-structured-2-4-sparsity`)

- 분류: `sparsity`
- 병목: `compute-bound`, `memory-bandwidth`
- 사용 저장소: 2개

다른 이름: 2:4 희소 FP8 GEMM(CUTLASS sm9x) + 희소 압축 변환 커널, 행별 스케일 결합 / n:m(2:4) 반구조 희소 마스크를 m열마다 OBS 점수 w²/[H⁻¹]²_ii 최소 n개로 선택

## 사례

### [IST-DASLab/sparsegpt](../../analyses/IST-DASLab__sparsegpt.md)

- 근거: [sparsegpt.py · SparseGPT.fasterprune (prunen/prunem)](https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py)
- 학습에 쓰는 법: 희소 텐서코어 가속을 노리는 추론용 정책망은 2:4 마스크를 OBS 점수로 고른다
- 함정: 2:4 만 Ampere+ 희소 텐서코어로 실제 가속, 비구조 50%는 이 저장소만으론 속도 이득 없음(추정: 전용 커널 필요)

```
if prunen != 0 and i % prunem == 0:
    tmp = W1[:, i:(i + prunem)] ** 2 / (torch.diag(Hinv1)[i:(i + prunem)].reshape((1, -1))) ** 2
    mask1.scatter_(1, i + torch.topk(tmp, prunen, dim=1, largest=False)[1], True)
```

### [pytorch/ao](../../analyses/pytorch__ao.md)

- 근거: [torchao/csrc/cuda/rowwise_scaled_linear_sparse_cutlass/rowwise_scaled_linear_sparse_cutlass.cuh · rowwise_scaled_linear_sparse_kernel_cutlass_sm9x](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/csrc/cuda/rowwise_scaled_linear_sparse_cutlass/rowwise_scaled_linear_sparse_cutlass.cuh), [torchao/csrc/cuda/to_sparse_semi_structured_cutlass_sm9x/to_sparse_semi_structured_cutlass_sm9x.cuh · to_sparse_semi_structured_cutlass_sm9x](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/csrc/cuda/to_sparse_semi_structured_cutlass_sm9x/to_sparse_semi_structured_cutlass_sm9x.cuh)
- 효과: claim: 추론 1.1배(SAM), 학습 1.3배(ViT); source: README.md; conditions: 블로그 링크
- 학습에 쓰는 법: 2:4 희소는 학습 중에도 순전파 GEMM 가속에 쓸 수 있다(ViT 1.3배)

