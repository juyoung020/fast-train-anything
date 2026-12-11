# 피벗 QR 의 수치 랭크 판정을 1e-6×최대피벗으로 엄격히 (`rank-revealing-pivot-threshold`)

- 분류: `convergence-control`
- 병목: `correctness-risk`, `ill-conditioning`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [precice/precice](../../analyses/precice__precice.md)

- 근거: [src/mapping/device/KokkosPUMKernels_Impl.hpp · do_batched_qr — We use 1e-6 as threshold](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/device/KokkosPUMKernels_Impl.hpp)
- 학습에 쓰는 법: 배치 최소제곱에서 퇴화 소문제를 자체 랭크 기준으로 걸러 NaN 전파 방지
- 함정: 라이브러리 기본 기준(10·max_diag·eps)은 불안정하다고 명시

