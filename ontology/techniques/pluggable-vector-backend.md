# NVector 추상화 하나로 serial/OpenMP/pthreads/CUDA/HIP/SYCL/RAJA/MPI 백엔드 교체 (`pluggable-vector-backend`)

- 분류: `sim-porting`
- 병목: `developer-time`
- 사용 저장소: 1개

## 사례

### [llnl/sundials](../../analyses/llnl__sundials.md)

- 근거: [src/nvector/ · cuda, hip, sycl, openmp, raja, mpiplusx, manyvector](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/nvector/)
- 학습에 쓰는 법: 적분기 알고리즘은 그대로 두고 벡터 연산 계층만 GPU 로 바꿔 포팅 범위를 좁힌다.

