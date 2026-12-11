# GRPO (DeepSeekMath arXiv 2402.03300) · R1
출처: https://arxiv.org/abs/2402.03300 , https://github.com/deepseek-ai/DeepSeek-R1
- critic 제거: 질문당 G=64 답, 보상 (r−mean)/std 를 모든 토큰 이점으로(과정 감독은 이후 단계 정규화 보상 합).
- KL 은 보상이 아닌 손실에, 추정기 π_ref/π − log(π_ref/π) − 1. β=0.04, lr 1e-6, 최대 1024 토큰, 배치 1024, 탐색당 1회 업데이트. 보상 모델 재학습에 과거 데이터 10% 재생.
- 효과: PPO 의 가치망 메모리·학습 제거.
- R1: SFT 없는 RL(R1-Zero), 증류가 소형 직접 RL 보다 낫다.
- V3.2 안정화(arXiv 2512.02556): 중요도 보정 비편향 KL, 괴리 큰 음수 이점 서열 마스킹, Keep Routing, Keep Sampling Mask, RL 계산 > 사전학습의 10%.
