# alphaville/optimization-engine (OpEn) (relevance: partial)

## 개요
비볼록 파라메트릭 최적화를 위한 임베디드 솔버 생성기다. 흐름은 CasADi 기호 모델 → C 함수 → Rust 솔버 크레이트이고, 여기에 PyO3 바인딩이나 TCP 서버 템플릿을 붙인다. 내부 솔버는 PANOC, 일반 제약은 ALM/PM 외부 루프로 처리한다.

## 속도 주장
| 항목 | 값 | 출처 |
|---|---|---|
| Intel Atom에서 MAV NMPC | 20 Hz, CPU 15 % | README (사례 1건, 비교 벤치 없음) |

## 기법
1. **PANOC** (`rust/src/core/panoc/panoc_engine.rs`): 전진-후진 고정점 잔차 `gamma_fpr`에 L-BFGS를 적용해(`lbfgs_direction`) 방향을 만들고 선탐색한다. 사영이 쉬운 집합(박스, 볼, 심플렉스, SOC 등. `rust/src/constraints`)에서 1차 정보만으로 준뉴턴 수렴을 얻는다.
2. **Lipschitz 백트래킹**: 처음 L은 국소 추정(`lipschitz_estimator.rs`)으로 잡는다. 하강 조건을 어기면 L을 2배, γ를 1/2로 바꾸고 L-BFGS 버퍼를 비운다. 비용이 비유한값이 되면 오류로 멈춘다.
3. **캐시 객체 재사용** (`PANOCCache`, `AlmCache`): 작업 벡터를 미리 할당해 둔다. MPC처럼 반복해서 부를 때 할당이 없고, 이전 해로 웜스타트할 수 있다.
4. **ALM/PM 스케줄** (`alm_optimizer.rs`): 페널티는 ×5(기본값)로 키우되 제약 위반이 θ 비율만큼 줄지 않을 때만 키운다. 내부 허용오차는 ε←max(ε, βε)로 점점 조인다.
5. **코드 생성**: 파라미터는 런타임 입력이라 값이 바뀌어도 다시 컴파일하지 않는다.

## 검증·측정
- Rust 단위 테스트(`core/panoc/tests.rs`, `alm/tests.rs`, `constraints/tests.rs`).
- `python/test/benchmark_open.py`: pytest-benchmark로 warmup 20회, 1500 라운드를 돈다. 파라미터는 무작위다.

## 학습에 쓰는 법
- 학습 루프 안에서 매 스텝 호출하는 작은 최적화(안전 필터, MPC 정책 개선)는 코드 생성 Rust 모듈로 만들고 캐시를 재사용한다.
- 제약 RL의 승수와 허용오차 스케줄은 ALM에서 가져온다.

## 출처
- https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/core/panoc/panoc_engine.rs
- https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/core/panoc/panoc_cache.rs
- https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/alm/alm_optimizer.rs
- https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/python/test/benchmark_open.py
