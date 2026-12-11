# 연속 운용점 사이 경계층 해를 이어 쓰고 필요할 때만 재초기화 (`solver-warm-start-reuse`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- 근거: [src/fortran/xfoil_driver.f90 · run_op_points (xfoil_init_BL 규칙, reinitialize=.false.)](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/xfoil_driver.f90)
- 학습에 쓰는 법: 연속 파라미터 스윕·연속 스텝의 내부 반복 풀이는 이전 해를 초기값으로 쓰고 실패·방향 전환 때만 초기화한다.

```
!   .false.   init will be done only
!             - at the first op_point
!             - when the flap angle is changed (new foil is set)
!             - when a point didn't converge
!             - when the direction of alpha or cl changes along op points
```

