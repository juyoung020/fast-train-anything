# 시뮬 i 의 난수 시드를 (스터디 시드, 인덱스)에서 유도해 직렬·병렬·워커 수와 무관하게 같은 입력 (`index-derived-seeding`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [RocketPy-Team/RocketPy](../../analyses/RocketPy-Team__RocketPy.md)

- 근거: [rocketpy/simulation/monte_carlo.py · MonteCarlo.simulate(random_seed), _study_seed, __run_in_parallel](https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/rocketpy/simulation/monte_carlo.py), [tests/unit/simulation/test_monte_carlo_seeding.py · 시드 테스트](https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/tests/unit/simulation/test_monte_carlo_seeding.py)
- 학습에 쓰는 법: 병렬 롤아웃·도메인 랜덤화에서 환경 i 의 시드를 인덱스에서 유도해 GPU/프로세스 수를 바꿔도 같은 실험을 재현한다.
- 함정: 워커별 시드는 워커 수가 바뀌면 결과가 바뀜 — 인덱스 시드로 해결

```
# No seed per worker any more: every simulation takes its own
# from its index, so the workers are interchangeable and how
# many there are does not reach the sampling.
```

