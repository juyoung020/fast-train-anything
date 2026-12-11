# 병렬성과 무관한 텐서 조각 메타데이터로 저장, 로드 시 새 병렬 설정에 맞춰 자동 리샤딩 (`load-time-resharding`)

- 분류: `data-pipeline`
- 병목: `developer-time`
- 사용 저장소: 1개

## 사례

### [ByteDance-Seed/ByteCheckpoint](../../analyses/ByteDance-Seed__ByteCheckpoint.md)

- 근거: [bytecheckpoint/planner/fsdp/fsdp_planner.py · FSDP load planner](https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/planner/fsdp/fsdp_planner.py), [demo/fsdp_save_reshard.py · 8 GPU 저장 → 4 GPU 재개](https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/demo/fsdp_save_reshard.py)
- 효과: claim: 로드 최대 8.80배 빠름; source: https://arxiv.org/abs/2407.20143; conditions: 논문
- 학습에 쓰는 법: 장애 후 GPU 수가 바뀐 채로 재개하거나, 학습 체크포인트를 평가·RL 설정으로 바로 옮길 때 변환 스크립트를 없앤다.

