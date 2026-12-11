# xuecy22/AeroPlanax (Planax)

- 분야: 고정익 / JAX 6-DOF 항공기 + 미사일, 다중 에이전트 RL
- 라이선스: 없음, 별 16

## 무엇을 시뮬레이션하나
- NeuralPlane과 같은 hifi F-16을 실제 테이블 삼선형 보간으로 계산 (`trilinear_interp`, `searchsorted`)
- 쿼터니언 자세, Euler 적분, 50 Hz
- 미사일, J20(카나드) 모델 추가 (`envs/core/simulators/fighterplane/dynamics.py`)
- 환경: Heading, Formation, End-to-End Combat(셀프플레이), PPO/MAPPO 기준선, Tacview 리플레이 출력

## 속도 주장
- README에 수치 없음 ("thousands of parallel roll-outs on a single GPU"만) → 정규화 불가

## 속도를 낸 방법 (`envs/aeroplanax.py:270–294`)
- `jax.jit`으로 env.step 전체 컴파일
- 비행기 단위 `vmap`
- 하위 스텝은 `lax.scan`
- float32 (JAX 기본)
- 잠금된 `env_min.yml`로 재현성

## 검증
- 찾지 못함

## 주의할 점 (코드 버그)
- 테이블 축 순서는 (DH, beta, alpha)인데 `delta_Cx_lef = _Cx_lef((alpha,beta)) - _Cx((alpha, beta, 0))` 등 차분 항이 alpha를 승강타 자리에, 0을 alpha 자리에 넣음 → lef·r30·a20 증분 계수 오류
- 교훈: 정답 대조 검증이 없으면 빠른 코드도 틀린 물리를 돌린다
