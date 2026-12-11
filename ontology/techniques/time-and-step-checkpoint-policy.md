# 최소 시간 간격(save_interval) 임시 체크포인트 + 스텝 정책 영구 체크포인트를 함께, 오래된 임시본 삭제 (`time-and-step-checkpoint-policy`)

- 분류: `postprocessing-reduction`
- 병목: `postprocessing-cost`, `serialization`
- 사용 저장소: 1개

## 사례

### [marin-community/levanter](../../analyses/marin-community__levanter.md)

- 근거: [src/levanter/checkpoint.py · Checkpointer (save_interval, step_policies, keep_params)](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/checkpoint.py)
- 학습에 쓰는 법: 체크포인트 빈도를 벽시계 기준으로 제한해 저장 비용 비율을 고정.

