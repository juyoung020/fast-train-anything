# 범용 참조 구현 하나 + 정확한 타입·dtype·크기 영역에서만 켜지는 고속 경로, 영역 밖이면 자동 폴백, 공개 API 불변 (`domain-gated-fast-path`)

- 분류: `verification`
- 병목: `correctness-risk`, `developer-time`
- 사용 저장소: 1개

## 사례

### [optiland/optiland](../../analyses/optiland__optiland.md)

- 근거: [docs/developers_guide/performance_internals.rst · The equivalence rule / Overview 표](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/docs/developers_guide/performance_internals.rst), [optiland/surfaces/_trace_plan.py · trace_with_plan (영역 밖이면 False 반환)](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/surfaces/_trace_plan.py)
- 학습에 쓰는 법: 환경 스텝의 CUDA/컴파일 경로는 지원 설정에서만 켜고 나머지는 원본 경로로 — 결과는 비트 대조로 보증
- 함정: 서브클래스가 단계를 바꿀 수 있어 isinstance 가 아니라 type(x) is T 로 검사
- 함정: 고속 경로마다 끄는 스위치(_ENABLED)와 확인용 spy 지점을 문서화

```
In a stated domain, a fast path gives results that are bit-identical to the
results of the generic code. Outside that domain, the generic code runs.
The type checks are exact (type(x) is T), because a subclass can add a step.
```

