# DeepSeek 추론 시스템 (Day 6 개요 + DeepInfer 배포 Q&A)
출처: https://github.com/deepseek-ai/open-infra-index/blob/56d86855fcf6e08fdfd45ce6280bd24322c93351/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md , https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md
## V3/R1 (2025-02)
- 256 중 8 전문가 활성 → 큰 배치 필요 → 교차 노드 EP. 프리필 EP32/DP32, 디코드 EP144/DP144. PD 분리.
- 이중 마이크로배치(프리필), 디코드는 어텐션 2분할 5단 파이프라인.
- 노드당 프리필 73.7k / 디코드 14.8k tok/s, 디스크 KV 적중 56.3%, 평균 출력 20~22 tok/s, 평균 KV 길이 4,989.
- 낮/밤 노드 재배치(밤에는 학습에).
## V4.1-Flash (2026-11, DeepInfer)
- E/P/D 분리 + 저장 노드. 프리필은 HBM 허용 최소 EP(2~8), 디코드는 최대(Wide-EP 64~128).
- EPLB 4/100/1,000(프리필), 1/1,000/10,000(디코드), moe_lb 1.045~1.090.
- KV: 3FS 전용 클러스터(모든 프리필이 모든 접두 적중 → 접두 친화 라우팅 불필요), 10+2 EC, 11개 중 10 응답으로 복원, GPU 당 약 14.4 TB, 서버당 SSD 20×30.73TB·읽기 40 GB/s.
- 해시 체인 접두 매칭은 메타만, KV 가져오기는 별도 프로세스, 스왑인은 GDR(SM 미사용)로 층별 겹침.
- SWA bounded replay, 신뢰도 기반 가변 검증(+4~7% 운영점), 제로 오버헤드 스케줄러, 구조화 출력 비동기 컴파일.
- 장애: 남은 건강 GPU 수로 EP 크기 재결정, 종료 예고 시 1분 유예 후 요청+KV 를 다른 엔진으로 이관.
