# 샘플러·귀속 로직을 Lean으로 형식 증명하고 추출 코드와 대조 (`formally-verified-profiler-core`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [plasma-umass/scalene](../../analyses/plasma-umass__scalene.md)

- 근거: [formal/lean/Scalene/MemorySampler.lean · interval > 0 전제](https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/formal/lean/Scalene/MemorySampler.lean), [formal/extract/scalene_verified_core.py · 추출된 검증 코어](https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/formal/extract/scalene_verified_core.py)
- 학습에 쓰는 법: 측정 도구도 틀릴 수 있으니 핵심 계산(귀속·샘플링)은 성질 테스트로 고정

