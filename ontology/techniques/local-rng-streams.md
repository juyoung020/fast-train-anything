# 전역 RNG 대신 호출마다 지역 생성기 (`local-rng-streams`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- 근거: [src/pysurrogate/core/partitioning.py · Partitioning.do](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/core/partitioning.py)
- 학습에 쓰는 법: 병렬 환경·평가 워커마다 독립 시드 스트림을 두어 재현성과 간섭 제거.

```
Using local generators (never the module globals) keeps partitioning from perturbing any other code's
RNG state and lets concurrent partitionings run without interfering.
```

