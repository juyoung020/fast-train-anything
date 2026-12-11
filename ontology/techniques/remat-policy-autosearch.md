# 텐서별 remat/offload/device 설정을 바꿔 가며 컴파일 메모리 추정으로 '맞는 최대 배치 + 최소 재계산' 정책을 이분 탐색 (`remat-policy-autosearch`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `developer-time`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [AI-Hypercomputer/maxtext](../../analyses/AI-Hypercomputer__maxtext.md)

- 근거: [.agents/skills/maxtext-remat-estimator/SKILL.md · remat_policy=custom <tensor>=remat|offload|device](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/.agents/skills/maxtext-remat-estimator/SKILL.md)
- 학습에 쓰는 법: 메모리 한계에서 재계산·호스트 오프로드 조합을 손으로 고르지 말고 컴파일 메모리로 탐색.
- 함정: 탐침마다 전체 컴파일 — 큰 모델은 오래 걸림.

