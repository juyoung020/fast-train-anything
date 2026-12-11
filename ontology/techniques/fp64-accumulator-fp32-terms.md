# 항 계산은 float32, 원자 누적기만 float64 — 실행 간 기울기 퍼짐 5.1e-6 → 1.5e-14 로 IPOPT 선탐색 정체 제거 (`fp64-accumulator-fp32-terms`)

- 분류: `precision`
- 병목: `iteration-count`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [leggedrobotics/foci](../../analyses/leggedrobotics__foci.md)

- 근거: [src/environment/convolution.py · kernel_forward_static (intermediate float64)](https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/environment/convolution.py)
- 효과: claim: gradient run-to-run spread 5.1e-6 -> 1.5e-14; source: src/environment/convolution.py; conditions: 2e5 장애물, 7 몸체 점
- 학습에 쓰는 법: GPU 원자 합으로 만든 손실·기울기를 결정적 최적화기(선탐색·BFGS)에 넣을 땐 누적기만 FP64 로 올려 지터를 없앤다.
- 함정: 원자 누적 순서는 비결정적 — 누적기 정밀도로 흔들림 크기를 줄일 뿐 비트 결정성은 아님

```
# stays in float32 (that is the precision of the uploaded splat data), but the
# ACCUMULATORS are float64.  Measured on 2e5 obstacles and 7 body points, the
# gradient's run-to-run spread at a FIXED x is 5.1e-6 relative with a float32
# accumulator and 1.5e-14 with a float64 one.  5e-6 of jitter on the gradient
# is enough to stall IPOPT's line search near its 1e-3 tolerance
```

