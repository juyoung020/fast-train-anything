# 학습↔추론 서로 다른 샤딩 간 가중치 동기화 계획을 초기화 때 한 번 만들어 검증 후 매 반복 재사용 (`planned-cross-sharding-param-sync`)

- 분류: `communication-overlap`
- 병목: `communication`, `gpu-idle`
- 사용 저장소: 1개

## 사례

### [alibaba/ChatLearn](../../analyses/alibaba__ChatLearn.md)

- 근거: [chatlearn/synchronizer/parameter_sync.py · MCoreParameterSyncGroup.initialize / sync](https://github.com/alibaba/ChatLearn/blob/b7af31a972eb6c420ef0b5c04ea920820d68f784/chatlearn/synchronizer/parameter_sync.py), [chatlearn/synchronizer/mappers/megatron_llm_mapper.py · Megatron→vLLM 이름·샤드 매핑](https://github.com/alibaba/ChatLearn/blob/b7af31a972eb6c420ef0b5c04ea920820d68f784/chatlearn/synchronizer/mappers/megatron_llm_mapper.py)
- 효과: claim: 70B+70B 에서 기존 대비 137% 향상(시스템 전체); source: README.md; conditions: N+N 구성
- 학습에 쓰는 법: RL 매 반복 가중치 동기화에서 매핑·통신 그룹 계산을 없애고 통신만 남긴다.
- 함정: 계획을 실제 통신 전에 검증할 방법이 없다는 주석(validate_sync_mapping 로 일부만)

```
planner = get_planner_cls(self.src_model, self.dst_model)(...)
self.plan = planner.make_plan(self.src_model, self.dst_model)
planner.setup_synchronizer(self.src_model, self.dst_model, self.plan)
```

