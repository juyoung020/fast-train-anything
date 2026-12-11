# DeepSeek-V3.2 (arXiv 2512.02556) — DSA
출처: https://arxiv.org/abs/2512.02556
- 라이트닝 인덱서: 소수 헤드, ReLU, FP8 가능. 쿼리당 top-k=2048 키. 코어 어텐션 O(L²)→O(Lk), 인덱서는 O(L²) 지만 저렴.
- MLA 의 MQA 모드 위에 구현(잠재 KV 를 모든 헤드가 공유).
- 밀집 워밍업: 인덱서만, KL(헤드 합 어텐션 L1 정규화 목표), lr 1e-3, 1,000 스텝 × 16×128K = 2.1B 토큰. 희소 학습: lr 7.3e-6, 15,000 스텝 × 480×128K = 943.7B 토큰.
- RL: 사후 RL 계산 > 사전학습 10%, 에이전트 환경 1,827개·과제 85,000.
- 코드: deepseek-ai/DeepSeek-V3.2-Exp, top-k 커널 deepseek-ai/DeepSelect.
