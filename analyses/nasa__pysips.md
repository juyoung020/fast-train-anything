# nasa/pysips 분석

- 커밋 6fb2fc66ba03c791b3aae12076f4a7efcd087a46 / 별 16 / 파이썬 / relevance: partial

## 개요
NASA Langley 의 베이지안 기호 회귀. 식 그래프(bingo AGraph)를 입자로 하는 SMC(smcpy) 위에 돌연변이·교차 제안의 Metropolis 커널을 얹고, Laplace 근사 정규화 주변우도(NMLL)로 식을 점수화한다. 계산 고속화보다는 "예산 안에서 끝내기"와 메모리 관리 기법이 쓸 만하다.

## 속도 주장
없음.

## 기법
1. **마지막 세대만 저장** (`pysips/sampler.py` `_SingleStepStorage`): smcpy 기본 InMemoryStorage 는 매 세대 num_particles 개 AGraph 를 쌓아 메모리가 커진다. 마지막 step 만 남기고 phi·mutation_ratio 스칼라만 이력에 추가.
2. **예산별 샘플러 선택** (`_smc_call`): max_time → FixedTimeSampler, max_equation_evals → MaxStepSampler(evals // (입자×MCMC 수)), 둘 다 없으면 AdaptiveSampler.
3. **상수 최적화 다중 시작** (`laplace_nmll.py`): 현재 상수로 1회(웜스타트) + 균등 [-5,5] 무작위 재시작, 최고 NMLL 채택.
4. **템퍼링 SMC**: phi 를 적응적으로 올리며 우도 투입. 기본 5000 입자 × MCMC 10.
5. 체크포인트: PickleStorage 로 중단 재개.

## 검증
- tests/unit·integration·regression 3층, ci/release_gate.py 로 배포 게이트.

## 반면교사
- `smc._mutator._compute_cov = False` 로 라이브러리 내부를 해킹.

## 학습에 쓰는 법
개체군 기반 탐색(ES·PBT)에서 이력 메모리 억제, 벽시계/평가 예산 두 모드 제공, 웜스타트+소수 재시작을 그대로 차용.

## 출처
- https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/sampler.py
- https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/laplace_nmll.py
- https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/metropolis.py
