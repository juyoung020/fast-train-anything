# deepseek-ai/open-infra-index
오픈소스 주간(2025-02) 목차, Day 6 추론 시스템 개요, 추론 엔진 공개 방침, Fire-Flyer(SC24)·ISCA25 논문 링크. 상세 요약은 [ref__deepseek-inference-system](ref__deepseek-inference-system.md).
- 운영: H800 노드당 프리필 입력 약 73.7k tok/s, 디코드 출력 약 14.8k tok/s. 24시간 입력 608B 중 342B(56.3%) 디스크 KV 캐시 적중. 피크 278 노드, 평균 226.75 노드. 비용 대비 이론 수익률 545%.
- 병렬: 프리필 EP32/DP32(4노드, 복제 전문가 32), 디코드 EP144/DP144(18노드). 프리필 마이크로배치 2개 교대, 디코드는 어텐션을 2단계로 나눈 5단 파이프라인.
- 정밀도: 행렬곱·dispatch FP8, MLA 코어·combine BF16(학습과 동일).
- 부하 분산기 3종: 프리필(코어 어텐션 계산·입력 토큰 수), 디코드(KV 사용량·요청 수), EP(최대 dispatch 수신량 최소화).
출처: https://github.com/deepseek-ai/open-infra-index/blob/56d86855fcf6e08fdfd45ce6280bd24322c93351/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md
