# HIPS/autograd 분석

- 커밋 0d32db035f6f35d10030299379259d4316644d04 / 별 7.6k / MIT / relevance: partial

## 개요
NumPy 함수 호출을 `primitive` 래퍼가 Box 로 추적해 VJPNode 그래프를 만들고, `backward_pass` 가 토폴로지 순서로 VJP 를 적용한다. jit 은 없고 파이썬 오버헤드가 크지만, 기울기 비용을 줄이는 고전 패턴이 깔끔하게 구현돼 있다.

## 속도 주장
- `hessian_tensor_product`: 벡터에 대해 원 함수의 "roughly 4x" 시간(독스트링).

## 기법
1. **checkpoint** (`differential_operators.py`): 원 함수를 primitive 로 등록하고 VJP 에서 `make_vjp` 를 다시 실행 → 중간값 저장 없음.
2. **make_hvp**: grad(fun) 의 VJP 를 만들어 같은 점에서 여러 HVP 재사용.
3. **고정점 암시 미분** (`misc/fixed_points.py`): 역방향도 고정점 반복으로 adjoint 해를 구함.
4. **odeint adjoint** (`scipy/integrate.py`): Froehlich 2017 확장 상태 역적분.
5. **asv 벤치**: 추적/역전파/메모리 분리.

## 검증
- `test_util.check_grads`: 유한차분 대조.

## 반면교사
- 연산 단위 파이썬 추적 → 작은 스칼라 연산이 많은 시뮬 루프 미분에는 부적합(추정). 현대 대안은 JAX jit.

## 학습에 쓰는 법
긴 롤아웃 BPTT 는 구간 checkpoint, 안쪽 풀이는 암시 미분, 자연 기울기류는 HVP 캐시.

## 출처
- https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/differential_operators.py
- https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/misc/fixed_points.py
- https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/scipy/integrate.py
- https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/core.py
- https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/benchmarks/bench_core.py
