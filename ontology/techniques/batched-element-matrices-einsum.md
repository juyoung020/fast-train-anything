# 요소별 국소 강성·변환을 루프 대신 (요소, 12, 12) 배치 einsum으로 (`batched-element-matrices-einsum`)

- 분류: `vectorization`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LSDOlab/aframe](../../analyses/LSDOlab__aframe.md)

- 근거: [aframe/core/beam.py · Beam._transform](https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/aframe/core/beam.py), [aframe/core/beam.py · Beam._vectorized_transforms](https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/aframe/core/beam.py)
- 학습에 쓰는 법: 개체(요소·환경)마다 같은 소형 행렬 연산은 배치 축을 앞에 둔 einsum 하나로.

```
T_transpose = csdl.einsum(transforms, action='ijk->ikj')
T_transpose_K = csdl.einsum(T_transpose, local_matrices, action='ijk,ikl->ijl')
return csdl.einsum(T_transpose_K, transforms, action='ijk,ikl->ijl')
```

