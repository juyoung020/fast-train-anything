# C++ 유한체적 A·x(내부+경계 잔차)를 (`openmp-matrix-free-stencil`)

- 분류: `cpu-parallel`
- 병목: `memory-capacity`
- 사용 저장소: 1개

## 사례

### [nasa/puma](../../analyses/nasa__puma.md)

- 근거: [cpp/src/utilities/solvers/fv_diffusion/fv_AMatrix.cpp · FV_AMatrix::A_times_X](https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/cpp/src/utilities/solvers/fv_diffusion/fv_AMatrix.cpp)
- 학습에 쓰는 법: CPU 격자 시뮬의 기본 병렬 구조.

