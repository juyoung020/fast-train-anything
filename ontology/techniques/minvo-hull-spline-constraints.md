# B-spline 제어점을 MINVO 기저로 바꿔 속도·가속도 제약을 볼록 껍질 꼭짓점 몇 개로 표현 (`minvo-hull-spline-constraints`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개

## 사례

### [leggedrobotics/foci](../../analyses/leggedrobotics__foci.md)

- 근거: [src/optimization/problem.py · minvo_hulls](https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/optimization/problem.py)
- 학습에 쓰는 법: 연속 궤적 제약을 샘플 점 다수 대신 껍질 꼭짓점 제약으로 바꿔 제약 수를 줄인다.

