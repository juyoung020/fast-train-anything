# 배치 크기·최대 시퀀스 길이·어텐션 창을 학습 진행에 따라 키우는 스케줄 (`batch-seqlen-schedule`)

- 분류: `training-loop`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [track_1_short/schedule.py · schedule](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/schedule.py), [records/track_1_short/2025-11-29_BatchSizeSchedule/README.md · README](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_1_short/2025-11-29_BatchSizeSchedule/README.md)
- 학습에 쓰는 법: 초반엔 작은 배치·짧은 문맥으로 스텝을 많이, 후반에 키워 기울기 잡음을 줄인다.
- 함정: shape가 바뀔 때마다 그래프·컴파일 키가 늘어난다 — 단계 수를 적게.

