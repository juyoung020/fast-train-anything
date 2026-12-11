# AS-RTI — 예측 상태로 준비 단계에서 레벨 A~D(선형계 재사용~완전 반복)만큼 추가 반복 (`as-rti-advanced-step`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [acados/acados](../../analyses/acados__acados.md)

- 근거: [acados/ocp_nlp/ocp_nlp_sqp_rti.c · as_rti_level LEVEL_A..LEVEL_D, as_rti_advancement_strategy SIMULATE_ADVANCE, as_rti_iter](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_nlp/ocp_nlp_sqp_rti.c)
- 학습에 쓰는 법: 다음 상태를 시뮬로 예측해 준비 단계에서 미리 몇 번 더 수렴시켜 피드백 품질을 높인다.
- 함정: LEVEL_C 는 비선형 부등식, LEVEL_B 는 소프트 제약 미구현

