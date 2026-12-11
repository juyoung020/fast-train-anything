# 텐서 스트라이드·matmul 차원을 128바이트·텐서코어 배수로 패딩 (`pad-strides-to-alignment`)

- 분류: `tensor-cores`
- 병목: `tensor-core-underuse`, `uncoalesced-access`
- 사용 저장소: 2개

다른 이름: M/N/K 가 텐서코어 크기 배수가 아니면 축을 패딩해 텐서코어 적용(TC_OPT=2), BEAM 에 PADTO 32 동작 / 텐서 스트라이드·matmul 차원을 128바이트·텐서코어 배수로 패딩

## 사례

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_inductor/config.py · shape_padding / comprehensive_padding / padding_alignment_bytes](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py)
- 학습에 쓰는 법: 관측 차원·은닉 폭을 8/16/64 배수로 맞추면 패딩 복사 없이 텐서코어 경로를 탄다
- 함정: CPU 에서는 기본 꺼짐(disable_padding_cpu) — 캐시 용량만 낭비

```
# Pad input tensors of matmul/bmm/addmm to leverage Tensor Cores in NVIDIA GPUs
shape_padding = os.environ.get("TORCHINDUCTOR_SHAPE_PADDING", "1") == "1"
# CUDA max memory transaction size is 128 bytes for a warp.
padding_alignment_bytes = 128
```

### [tinygrad/tinygrad](../../analyses/tinygrad__tinygrad.md)

- 근거: [tinygrad/codegen/opt/heuristic.py · hand_coded_optimizations (TC_OPT docstring)](https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/opt/heuristic.py), [tinygrad/codegen/opt/search.py · actions (BEAM_PADTO)](https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/opt/search.py)
- 학습에 쓰는 법: 정책망 폭이 애매하면 패딩으로 텐서코어 경로 확보

```
2: allows kernels with M, N, K axes that are not multiples of the tensor core dimensions by applying padding those axes as needed
```

