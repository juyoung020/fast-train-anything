# Numba @jitclass 상태·파라미터 구조체와 스칼라 공력 미계수 전개 및 역관성 텐서 사전 계산 (`numba-jitclass-scalar-unpack`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [flight-test-engineering/PSim-RCAM](../../analyses/flight-test-engineering__PSim-RCAM.md)

- 근거: [psim/physics.py · FDMState](https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/physics.py), [psim/config.py · spec](https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/config.py)
- 학습에 쓰는 법: Python 기반 동역학 커널에서 딕셔너리·소형 행렬 조회 대신 정적 타입 필드와 역관성 행렬 사전 계산으로 스텝당 인터프리터 비용을 줄인다.
- 함정: numba.experimental.jitclass는 실험적 API이며 SciPy integrate.ode 콜백에 직접 넘길 수 없어 Python 래퍼가 끼면 이득이 반감됨

```
@jitclass(state_spec)
class FDMState:
    ...
# Rate & Control Derivatives (Matrix/Array would be cleaner, but scalars are faster)
('INERTIA_TENSOR_b', float64[:,::1]),
('INV_INERTIA_TENSOR_b', float64[:,::1]),
```

