# saved_tensors_hooks 로 활성을 CPU 로 내리고 별도 스트림으로 전송 겹치기 (`activation-offload-saved-tensor-hooks`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [docs/source/reducing_memory_usage.md · Activation offloading](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md)
- 학습에 쓰는 법: 긴 문맥에서 체크포인트로도 모자랄 때 활성 피크를 CPU RAM 으로 넘긴다
- 함정: 출력 텐서처럼 곧 다시 쓰는 텐서는 오프로드하지 않음(크기·문맥 기준 선별)

