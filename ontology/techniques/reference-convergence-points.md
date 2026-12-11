# 배치 크기별 다중 시드 기준 수렴점(RCP) 로그로 제출 수렴 속도의 정상 범위 판정 (`reference-convergence-points`)

- 분류: `verification`
- 병목: `correctness-risk`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mlcommons/training](../../analyses/mlcommons__training.md)

- 근거: [recommendation/rcp_logs/gbs_8192/ · seed*.log](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/recommendation/rcp_logs/gbs_8192/), [llm_moe_pretraining/nemo/rcp_logs/15360/ · seed_1.out .. seed_6.out](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/llm_moe_pretraining/nemo/rcp_logs/15360/), [https://github.com/mlcommons/training_policies · RCP 규칙(training_rules)](https://github.com/mlcommons/training/blob/e309244f7f81ecb00da434cae98355a73fc50ff0/https://github.com/mlcommons/training_policies)
- 학습에 쓰는 법: 새 학습 설정을 넣을 때 기준 설정의 시드 5~10개 수렴 곡선 분포 안에 드는지 먼저 확인
- 함정: 기준보다 비정상적으로 빨리 수렴하면(운 좋은 시드·검증 누수) 정규화·거부 대상
- 함정: 시드 분산이 커서 한 번 실행으로 결론 내면 안 됨

