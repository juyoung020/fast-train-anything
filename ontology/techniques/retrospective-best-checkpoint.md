# 고정 스텝 수로 끝까지 돌리며 최고 N 개 체크포인트를 유지하고 끝난 뒤 고른다(능동적 조기 종료 불필요) (`retrospective-best-checkpoint`)

- 분류: `training-loop`
- 병목: `developer-time`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- 근거: [README.md · Saving checkpoints and retrospectively selecting the best checkpoint](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- 학습에 쓰는 법: RL 은 성능이 진동하므로 최고 N 개 보관 후 결정론 맞대결로 사후 선택.
- 함정: 검증 성능이 출렁이면 마지막 체크포인트가 최고가 아님

