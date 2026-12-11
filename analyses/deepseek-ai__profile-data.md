# deepseek-ai/profile-data
V3/R1 학습(EP64 TP1 4K, DualPipe 청크 쌍·4 MoE 층), 프리필(EP32, 4K, GPU당 16K 토큰), 디코드(EP128, GPU당 128 요청) PyTorch Profiler 트레이스.
- dual-microbatch-comm-overlap: 마이크로배치 2개로 all-to-all 을 상대 계산 뒤에 숨김. 프리필은 두 마이크로배치의 어텐션 부하를 같게 나눔(같은 프롬프트도 쪼갬). 디코드는 RDMA 발행 후 SM 을 모두 반납하고 계산 끝난 뒤 완료 대기(DeepEP 저지연 커널).
- 주의: 완전 균형 라우팅 모사, PP 통신 제외.
출처: https://github.com/deepseek-ai/profile-data/blob/449602428a1b023acb8a505d4f34fef536535db6/README.md
