# OpenMDAO/OpenMDAO — 다분야 설계 최적화 프레임워크 (relevance: partial)

## 개요
컴포넌트 그래프를 만들고, 각 컴포넌트의 해석적 편미분을 통합 미분 방정식으로 엮어 총미분을 낸다. 속도 수치는 없다.

## 기법
1. **희소성 자동 탐지와 색칠** (`openmdao/utils/coloring.py`): 무작위 섭동(1e-9)으로 전체 Jacobian을 3장 만들고, tol=1e-25로 0을 판정해 희소 패턴을 얻는다. 그 패턴으로 순방향, 역방향, 양방향(MNCO) 색칠을 한다. 풀이 수가 5 % 이상 줄지 않으면 색칠을 끈다(`_pct_improvement_good`). 함정: 무작위 점에서 우연히 나온 0을 구조적 0으로 오인할 수 있다. 이를 tol 스윕 옵션으로 완화한다.
2. **관련성 가지치기** (`openmdao/utils/relevance.py`): 지금의 미분 시드(설계변수 → 응답)와 무관한 시스템은 그래프 도달성으로 판정해 선형 풀이에서 뺀다. 결과는 (모델, wrt, of) 키로 캐시한다.
3. **JAX 컴포넌트 자동 jit** (`jax_utils.py`): compute 소스를 AST로 분석해 정적 self 속성을 뽑아 jit 정적 인자로 넘기고, np를 jnp로 바꾼다. 단, reshape처럼 정적 인자가 필요한 연산은 제외한다.

## 검증
- `check_partials`와 `check_totals`로 해석 편미분을 FD나 복소수 스텝 결과와 대조한다.

## 학습에 쓰는 법
- 시스템 식별이나 미분 가능 시뮬의 Jacobian은 희소성을 자동 탐지하고 색칠해서 패스 수를 줄인다. 이득이 작으면 끈다.
- 다중 출력 모델에서는 기울기에 관련 없는 하위 계산을 건너뛴다.
- 환경 설정값은 자동으로 static으로 분리해 재컴파일을 막는다.

## 출처
- https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/utils/coloring.py
- https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/utils/relevance.py
- https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/utils/jax_utils.py
