# 블록 크기 ≤8 이면 배치 GEMM 대신 브로드캐스트 원소곱+합(XLA 융합) (`small-block-elementwise`)

- 분류: `linear-algebra`
- 병목: `launch-overhead`, `memory-bandwidth`, `tensor-core-underuse`
- 사용 저장소: 2개

다른 이름: BLASFEO panel-major 소형 행렬 커널(syrk_ln_mn, potrf_l_mn, trsm, gemm_nt) 직접 호출, 행렬 끝 행에 벡터를 붙여 연산 융합 / 블록 크기 ≤8 이면 배치 GEMM 대신 브로드캐스트 원소곱+합(XLA 융합)

## 사례

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- 근거: [src/jaxrans/core/linalg.py · _matvec / _matmul (SMALL_BLOCK = 8)](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/core/linalg.py)
- 학습에 쓰는 법: 환경별 작은 행렬(4x4, 6x6) 연산은 batched matmul 대신 원소곱으로 써서 앞뒤 연산과 융합.

```
if block.shape[-1] <= SMALL_BLOCK:
    return jnp.sum(block * vector[..., None, :], axis=-1)
```

### [meco-group/fatrop](../../analyses/meco-group__fatrop.md)

- 근거: [include/fatrop/linear_algebra/blasfeo_wrapper.hpp · blasfeo 래퍼](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/include/fatrop/linear_algebra/blasfeo_wrapper.hpp), [src/ocp/aug_system_solver.cpp · RSQrqt / BAbt (행렬에 기울기 행 +1 을 붙인 nu+nx+1 차원)](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/src/ocp/aug_system_solver.cpp)
- 학습에 쓰는 법: 단계당 수~수십 차원의 작은 행렬 연산은 범용 BLAS 대신 소형 행렬 특화 커널 + 벡터를 행렬 마지막 행으로 융합
- 함정: BLASFEO panel-major 레이아웃은 호출마다 변환하면 이득이 사라짐(씨앗 메모)

```
// symmetric transformation, done a little different than in paper, in order to fuse LA operations
// AL[-1,:] <- AL[-1,:] + p_kp1^T
```

