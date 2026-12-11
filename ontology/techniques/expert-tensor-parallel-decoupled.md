# MoE 전문가에 별도 TP 차수(ETP)를 둬 어텐션 TP 와 전문가 병렬을 분리 (`expert-tensor-parallel-decoupled`)

- 분류: `parallelism-model`
- 병목: `communication`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [alibaba/Pai-Megatron-Patch](../../analyses/alibaba__Pai-Megatron-Patch.md)

- 근거: [examples/deepseek_v3/README.md · DeepSeek-V3-to-mcore-tp8-pp8-etp1-ep16](https://github.com/alibaba/Pai-Megatron-Patch/blob/a098ca5acbdeaf7172ce0393fa309b39a77506db/examples/deepseek_v3/README.md)
- 학습에 쓰는 법: 어텐션은 TP8 로 나누되 전문가는 ETP1·EP16 으로 전문가 GEMM 을 쪼개지 않아 효율 유지.
- 함정: 체크포인트 변환 시 ETP 도 맞춰야 함(변환기 인자)

