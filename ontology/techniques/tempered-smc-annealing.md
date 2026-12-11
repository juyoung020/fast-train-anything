# 적응 템퍼링(phi 0→1) SMC 로 우도를 점진 투입 (`tempered-smc-annealing`)

- 분류: `gradient-free`
- 병목: `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [nasa/pysips](../../analyses/nasa__pysips.md)

- 근거: [pysips/sampler.py · run_smc / AdaptiveSampler](https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/sampler.py), [pysips/metropolis.py · Metropolis.smc_metropolis](https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/metropolis.py)
- 학습에 쓰는 법: 다봉 탐색 공간(식 구조·정책 구조)에서 우도 가중을 서서히 올려 초기 붕괴 없이 개체군을 이동시키는 방법.
- 함정: 공분산 계산을 객체 파라미터 때문에 끔(smc._mutator._compute_cov = False 해킹) — 라이브러리 내부 속성 의존

