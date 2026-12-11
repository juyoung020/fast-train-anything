# alibaba/ChatLearn — PAI 정렬 학습 프레임워크
Megatron/FSDP2 + vLLM/SGLang 공존 RL. 7B+7B 52%, 70B+70B 137% 향상(README, DeepSpeed-Chat·OpenRLHF 대비).
핵심: `chatlearn/synchronizer/parameter_sync.py` — 전역 파라미터 id 로 학습·추론 샤딩 매핑 계획을 한 번 세워 재사용. Megatron→vLLM 매퍼(`mappers/`).
출처: https://github.com/alibaba/ChatLearn/blob/b7af31a972eb6c420ef0b5c04ea920820d68f784/chatlearn/synchronizer/parameter_sync.py
