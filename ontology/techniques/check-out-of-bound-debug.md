# 디버그 모드에서 컴파일러가 모든 전역 인덱스에 범위 검사 삽입 (`check-out-of-bound-debug`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- 근거: [taichi/transforms/check_out_of_bound.cpp · CheckOutOfBound](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/check_out_of_bound.cpp)
- 학습에 쓰는 법: GPU 커널의 조용한 범위 밖 쓰기를 개발 단계에서 잡음
- 함정: 느려서 디버그 전용

