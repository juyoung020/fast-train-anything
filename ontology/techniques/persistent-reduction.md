# 짧은 축소는 한 블록이 축소 축 전체를 레지스터에 올려 루프 없이 한 번에(다중 변형 런타임 선택) (`persistent-reduction`)

- 분류: `kernel-structure`
- 병목: `launch-overhead`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_inductor/config.py · triton.persistent_reductions / triton.multi_kernel](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py), [torch/_inductor/codegen/multi_kernel.py · MultiKernel.benchmark_sub_kernels](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/codegen/multi_kernel.py)
- 학습에 쓰는 법: LayerNorm·softmax·관측 정규화처럼 행 길이가 수백~수천인 축소는 행 하나를 한 블록 레지스터에 올린다
- 함정: 축소 길이가 크면 레지스터 스필 — multi_kernel 로 persistent/루프형 둘 다 만들어 실측 선택

```
# use alternate codegen for smaller reductions
persistent_reductions = (
    os.environ.get("TORCHINDUCTOR_PERSISTENT_REDUCTIONS", "1") == "1")
# 1/True: enable, use tuning to pick between different subkernels
# 2: enable, force using persistent reduction (for debugging)
```

