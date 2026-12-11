# CppAD 다중 방향 단일 스윕 Forward(1, n, I)로 n번 반복 대신 1회 테이프 순회로 밀집 야코비안 계산 (`single-sweep-vector-forward-jacobian`)

- 분류: `differentiation`
- 병목: `memory-bandwidth`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [onurtuncer/Aetherion](../../analyses/onurtuncer__Aetherion.md)

- 근거: [Aetherion/ODE/RKMK/Core/Newton.h · tape_jacobian](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/Newton.h), [Aetherion/ODE/RKMK/Core/NewtonOptions.h · NewtonOptions](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/NewtonOptions.h)
- 학습에 쓰는 법: 소·중규모 상태(예: 3-스테이지 Radau IIA 39x39)의 AD 야코비안 계산 시 테이프 메모리 트래픽을 n배 줄여 암시적 스텝과 선형화를 가속한다.
- 함정: 입력 차원 n이 비상수 출력 차원보다 크면 역방향 모드가 유리하므로 조건부로 기본 드라이버로 폴백해야 함

```
std::vector<double> directions(n * n, 0.0);
for (std::size_t j = 0; j < n; ++j) directions[n * j + j] = 1.0;
return tape.Forward(1, n, directions); // [n * i + j] = dy_i / dx_j
```

