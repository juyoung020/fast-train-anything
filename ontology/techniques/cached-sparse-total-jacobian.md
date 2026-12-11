# 점 집합별 희소 Jacobian(JT)을 캐시하고 설계변수 바뀔 때만 무효화, 여러 목적의 역전파를 행렬곱 한 번에 (`cached-sparse-total-jacobian`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/pygeo](../../analyses/mdolab__pygeo.md)

- 근거: [pygeo/parameterization/DVGeo.py · DVGeo.totalSensitivity, computeTotalJacobian, zeroJacobians](https://github.com/mdolab/pygeo/blob/c3dc89f78add0aa040e6647512a164c0c91076c3/pygeo/parameterization/DVGeo.py)
- 학습에 쓰는 법: 형상·파라미터 최적화 루프에서 변하지 않는 연쇄 Jacobian을 캐시하고 목적별 VJP를 배치로
- 함정: docstring: 함수가 많으면 한 번에 묶어 넘기는 것이 빠르다(N개 일괄)
- 함정: 설계변수 설정 시 JT를 None으로 만들어야 하며 빠뜨리면 낡은 감도

```
self.computeTotalJacobian(ptSetName, config=config)
dIdx_local = dIdpt.reshape(N, -1) @ self.JT[ptSetName].T
if comm: dIdx = comm.allreduce(dIdx_local, op=MPI.SUM)
```

