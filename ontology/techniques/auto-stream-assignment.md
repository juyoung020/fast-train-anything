# 연산자 그래프를 위상 정렬해 GPU 기여 노드에만 스트림을 배정하고 생산자 스트림을 재사용(동기화 최소화) (`auto-stream-assignment`)

- 분류: `launch-sync`
- 병목: `gpu-idle`, `host-sync`
- 사용 저장소: 1개

## 사례

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- 근거: [dali/pipeline/executor/executor2/stream_assignment.h · StreamAssignment (gpu_contributor, ready stream set)](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/pipeline/executor/executor2/stream_assignment.h)
- 학습에 쓰는 법: 여러 GPU 전처리 단계의 스트림·이벤트 수를 그래프 분석으로 줄인다

