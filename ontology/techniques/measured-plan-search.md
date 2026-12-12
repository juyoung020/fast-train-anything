# 플래너가 후보 분해를 실제 실행 시간으로 평가(measure_execution_time) (`measured-plan-search`)

- 분류: `autotuning`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개

다른 이름: 플래너가 후보 분해를 실제 실행 시간으로 평가(measure_execution_time), ESTIMATE 모드는 연산 수 휴리스틱, 시간 제한(timelimit) 과 wisdom 저장·재사용

## 사례

### [FFTW/fftw3](../../analyses/FFTW__fftw3.md)

- 근거: [kernel/planner.c · evaluate_plan](https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/kernel/planner.c), [api/import-wisdom.c · wisdom 불러오기](https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/api/import-wisdom.c)
- 학습에 쓰는 법: 학습 시작 시 커널 후보(블록 크기·분해) 를 실제로 재 고르고 결과를 장비별 파일로 캐시
- 함정: 측정 플랜은 생성이 느림 → wisdom 을 파일로 저장해 다음 실행에서 재사용
- 함정: 사이클 카운터가 없으면 추정으로 폴백

```
if (ESTIMATEP(ego)) {
    pln->pcost = X(iestimate_cost)(ego, pln, p);
} else {
    double t = X(measure_execution_time)(ego, pln, p);
    if (t < 0) {  /* unavailable cycle counter */
        goto estimate;
```

