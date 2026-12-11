# DeepSeek-V2 (arXiv 2405.04434) — MLA
출처: https://arxiv.org/abs/2405.04434
236B(활성 21B). 67B 밀집 대비 학습비 −42.5%, KV 캐시 −93.3%, 최대 생성 처리량 5.76배. MLA = 저랭크 잠재 KV + 분리 RoPE, 추론 시 업프로젝션 흡수(V3 inference/model.py absorb 경로).
ISCA25: 토큰당 KV 70.272 KB vs Qwen-2.5 72B 327.680 KB(4.66배), LLaMA-3.1 405B 516.096 KB(7.28배).
