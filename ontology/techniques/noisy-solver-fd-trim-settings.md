# 반복 CFD 와 결합된 트림은 FD 스텝을 크게(epsfcn 1e-3 (`noisy-solver-fd-trim-settings`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `numerical-drift`, `wallclock-eval-cost`
- 사용 저장소: 1개

다른 이름: 반복 CFD 와 결합된 트림은 FD 스텝을 크게(epsfcn 1e-3, 신호 대 잡음), 허용오차를 느슨히(xtol 1e-3, 잔차 누적), 첫 스텝을 작게(factor 0.1)

## 사례

### [DLR-AE/LoadsKernel](../../analyses/DLR-AE__LoadsKernel.md)

- 근거: [loadskernel/solution_sequences.py · SolutionSequences.iterative_trim](https://github.com/DLR-AE/LoadsKernel/blob/f7d90f147bce2492683b00fdadc3c007f15f09bd/loadskernel/solution_sequences.py)
- 학습에 쓰는 법: 잡음 섞인 시뮬(반복 해법·확률 요소) 위에서 트림·경사를 구할 땐 FD 스텝을 잡음보다 크게, 허용오차를 잔차 수준에 맞춘다.
- 함정: 내부가 반복법인 함수에 기본 FD 스텝(기계 정밀도 근처)을 쓰면 경사가 잡음뿐

```
so.fsolve(
    equations.eval_equations_iteratively, xfree_0, args=(0.0, 'trim'),
    full_output=True, epsfcn=1.0e-3, xtol=1.0e-3, factor=0.1)
```

