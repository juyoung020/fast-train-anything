# 그래디언트 체크포인트 경계 활성을 CPU 로 비동기 내리고 역전파 때 올리기 (`activation-checkpoint-cpu-offload`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- 근거: [unsloth/models/_utils.py · Unsloth_Offloaded_Gradient_Checkpointer (unsloth_zoo.gradient_checkpointing 에서 import)](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/models/_utils.py)
- 학습에 쓰는 법: 긴 문맥 LoRA 에서 층 입력만 CPU 에 보관해 GPU 활성 메모리를 층 수와 무관하게 만든다
- 함정: 실제 구현은 별도 저장소 unsloth_zoo 에 있음(이 저장소는 재수출만)

