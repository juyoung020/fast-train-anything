# 순환(gamma)과 5개 안정성 미분(alpha (`batched-primal-derivative-contraction`)

- 분류: `vectorization`
- 병목: `memory-bandwidth`, `wallclock-eval-cost`
- 사용 저장소: 1개

다른 이름: 순환(gamma)과 5개 안정성 미분(alpha, beta, p, q, r)을 (k, N) 행렬로 묶어 단일 Biot-Savart 기하 패스와 einsum으로 동시 평가

## 사례

### [byuflowlab/flightlab](../../analyses/byuflowlab__flightlab.md)

- 근거: [flightlab/vlm/nearfield.py · _stack_gamma](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/nearfield.py), [flightlab/vlm/nearfield.py · near_field_forces](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/nearfield.py), [flightlab/vlm/induced.py · induced_velocity](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/induced.py)
- 학습에 쓰는 법: 기하 커널 평가가 지배적인 물리 시뮬레이터에서 원시 상태와 복수 민감도(접선 미분)를 한 번의 기하 패스로 묶어 연산을 6배 가까이 절약한다.
- 함정: 청크당 기하 영향 텐서 Vb를 재사용하므로 미분 개수가 많을수록 이득이 크지만, 미분이 불필요한 호출에서는 derivatives=False로 k=1 경로를 써야 함

```
rows = [gamma] + [dgamma[name] for name in DERIVS]
# inside induced_velocity chunk loop:
out[:, a:b, :] += np.einsum("mnk,gn->gmk", Vb, Gj)
```

