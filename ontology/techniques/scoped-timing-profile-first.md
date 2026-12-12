# 시간 범위를 시작(임포트·빌드·컴파일)·워밍 스텝·그래프 리플레이·렌더·전송·메모리로 나누고 (`scoped-timing-profile-first`)

- 분류: `measurement`
- 병목: `developer-time`, `measurement-error`
- 사용 저장소: 1개

다른 이름: 시간 범위를 시작(임포트·빌드·컴파일)·워밍 스텝·그래프 리플레이·렌더·전송·메모리로 나누고, 프로파일로 근거를 본 뒤에만 변경을 고르며, 한 번에 하나(결합 설정은 제한 스윕), 전후 반복으로 분산 추정

## 사례

### [NVIDIA/skills](../../analyses/NVIDIA__skills.md)

- 근거: [skills/newton-performance/SKILL.md · ## 4. Measure, change, verify](https://github.com/NVIDIA/skills/blob/77df7e6e2c3d0183984e589eec71739a415a0f66/skills/newton-performance/SKILL.md)
- 학습에 쓰는 법: 학습 처리량 개선은 먼저 범위별로 재고, 프로파일 근거 → 단일 변수 변경 → 반복 측정 → 정확도 검사 통과 시만 유지.
- 함정: CPU 측정이나 소스 검토로 GPU 가속을 주장하지 말 것

```
Exclude warm-up, compilation, and the first graph launch from steady-state
timing, synchronize at the timing boundaries, and add only the
instrumentation the question needs.
```

