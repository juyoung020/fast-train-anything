# 입력 병목 점검표 — 데이터 비동거 IO, 비싼 온라인 전처리(오프라인 1회로), 메트릭 동기화가 prefetch 를 막는 숨은 장벽, 쓰지 않는 특성 조기 제거 (`input-pipeline-profile-checklist`)

- 분류: `preprocessing-reduction`
- 병목: `dataloader-stall`, `host-sync`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [google-research/tuning_playbook](../../analyses/google-research__tuning_playbook.md)

- 근거: [README.md · Optimizing the input pipeline](https://github.com/google-research/tuning_playbook/blob/7554a51f5d3002ba90308d39701b586f5a9b962e/README.md)
- 학습에 쓰는 법: 매 스텝 loss.item() 같은 장치→호스트 메트릭 동기화가 비동기 prefetch 를 깨뜨리는지 확인.
- 함정: 프로파일러(Perfetto/TF profiler)로 먼저 확인 — 원인은 작업마다 다름

```
Unintentional synchronization barriers that interfere with data pipeline
prefetching. For example, when synchronizing metrics between the device
and host in CommonLoopUtils
```

