# ODE 컴포넌트를 num_nodes 축 벡터화 — 모든 배치점에서 한 번의 호출로 평가, 대각 Jacobian 은 rows=cols=arange 로 선언 (`vectorized-ode-all-nodes`)

- 분류: `vectorization`
- 병목: `python-overhead`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [OpenMDAO/dymos](../../analyses/OpenMDAO__dymos.md)

- 근거: [dymos/examples/brachistochrone/brachistochrone_ode.py · setup (num_nodes, declare_partials(rows=arange, cols=arange))](https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/examples/brachistochrone/brachistochrone_ode.py)
- 학습에 쓰는 법: 궤적 최적화·환경 모델을 시점 축으로 벡터화해 파이썬 호출 1회, Jacobian 은 대각 희소로.
- 함정: 노드 간 결합이 없어야 대각 희소성이 성립한다.

```
arange = np.arange(self.options['num_nodes'])
self.declare_partials(of='vdot', wrt='theta', rows=arange, cols=arange)
```

