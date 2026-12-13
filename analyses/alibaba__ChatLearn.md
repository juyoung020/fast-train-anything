# alibaba/ChatLearn — PAI alignment training framework
Megatron/FSDP2 + vLLM/SGLang colocated RL. 52% improvement at 7B+7B and 137% at 70B+70B (README, versus DeepSpeed-Chat and OpenRLHF).
Key point: `chatlearn/synchronizer/parameter_sync.py`: a sharding-mapping plan between training and inference is built once using global parameter ids and reused. Megatron→vLLM mapper (`mappers/`).
Source: https://github.com/alibaba/ChatLearn/blob/b7af31a972eb6c420ef0b5c04ea920820d68f784/chatlearn/synchronizer/parameter_sync.py
