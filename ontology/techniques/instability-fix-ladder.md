# 불안정 처방 순서 — lr 을 5~10배 키워 불안정 확인 → warmup (`instability-fix-ladder`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `numerical-drift`
- 사용 저장소: 1개

다른 이름: 불안정 처방 순서 — lr 을 5~10배 키워 불안정 확인 → warmup(초기) → gradient clipping → 옵티마이저 변경 → pre-norm·잔차 0 초기화 → 마지막에 lr 낮추기

## 사례

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- 근거: [README.md · Potential fixes for common instability patterns](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md), [README.md · How to apply learning rate warmup](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- 학습에 쓰는 법: 학습 초반 발산 시 lr 부터 깎지 말고 warmup·clipping 으로 더 큰 lr 을 버티게 해 학습 속도를 지킨다.
- 함정: Norm(x + f(x)) 는 문제, x + f(Norm(x)) 로
- 함정: 최적 lr 이 실행 가능 경계에 붙어 있으면 불안정 신호 — lr 을 낮추는 건 최후 수단
- 함정: warmup 길이는 unstable_base_learning_rate 를 10배 키운 값에 맞춰 스윕

