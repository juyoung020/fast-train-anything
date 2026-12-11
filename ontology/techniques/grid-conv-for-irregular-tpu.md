# TPU에서는 입자를 복셀 칸(칸당 1개, 중심 오프셋 저장)에 넣고 이웃 변위를 (분리) 합성곱으로 계산 (`grid-conv-for-irregular-tpu`)

- 분류: `algo-selection`
- 병목: `tensor-core-underuse`, `uncoalesced-access`
- 사용 저장소: 1개

## 사례

### [jax-md/jax-md](../../analyses/jax-md__jax-md.md)

- 근거: [jax_md/tpu.py · module docstring](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/tpu.py)
- 학습에 쓰는 법: gather/scatter 가 느린 가속기(TPU)에선 불규칙 계산을 밀집 합성곱으로 바꿔 행렬 유닛 사용
- 함정: 입자가 칸 밖으로 못 따라가면(frustrated) 이웃을 잃을 수 있음

```
# 1) Particles are stored in pixel / voxel cells ... offset from the center and the ID
# 2) Displacements ... computed using either convolutions or separable convolutions
```

