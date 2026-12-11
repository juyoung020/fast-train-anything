# 탐색 단계에선 베이지안 최적화 대신 준무작위(저불일치) 탐색 — 적응성이 없어 병렬·사후 분석·탐색 공간 재정의에 유리 (`quasi-random-exploration-search`)

- 분류: `hyperparameter-optimization`
- 병목: `developer-time`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- 근거: [README.md · Why use quasi-random search instead of more sophisticated black box optimization algorithms during the exploration phase of tuning?](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- 학습에 쓰는 법: 보상 계수·lr 묶음을 GPU 여러 대에 한 번에 뿌릴 때 순서 의존이 없어 전부 동시에 던질 수 있다.
- 함정: 목표가 '통찰'인 탐색 단계용 — 최종 성능 극대화(활용 단계)엔 BO 가 낫다고 명시
- 함정: 시도가 실패(발산)해도 표본 분포가 망가지지 않아 실행 불가 영역 파악에 좋음

