# 단일 샘플 디코딩 지연 공략 — fp8 블록 양자화 롤아웃 + DeepEP 저지연 all2all + MTP 투기적 디코딩 (`rollout-decode-latency-stack`)

- 분류: `speculative-decoding`
- 병목: `communication`, `latency-bound`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [THUDM/slime](../../analyses/THUDM__slime.md)

- 근거: [docs/en/blogs/release_v0.1.0.md · Performance Optimization](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/blogs/release_v0.1.0.md), [docs/en/advanced/speculative-decoding.md · speculative decoding](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/advanced/speculative-decoding.md)
- 효과: claim: GLM4.5 355B-A32B 단일 샘플 <10 → 60-70 tokens/s; source: docs/en/blogs/release_v0.1.0.md; conditions: fp8+DeepEP+MTP
- 학습에 쓰는 법: RL 반복 시간의 상한인 최장 응답 디코딩 속도를 직접 올린다(perf/longest_sample_tokens_per_sec 감시)
- 함정: 긴 보정이 불가능하므로 fp8(보정 없는) 선택, 훈련-추론 불일치는 TIS 로 보정
- 함정: 학습 중 초안 모델은 갱신하지 않음

