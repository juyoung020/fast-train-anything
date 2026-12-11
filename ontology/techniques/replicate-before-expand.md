# 한 world 를 만들고 메시 근사·SDF 를 먼저 한 뒤 replicate 로 복제(공유) (`replicate-before-expand`)

- 분류: `memory-layout`
- 병목: `developer-time`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Scale to multiple worlds / Reduce startup time](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: 배치 환경 생성 시 비싼 전처리는 템플릿 하나에만 하고 복제.

```
build one world and copy it with ModelBuilder.replicate, approximating meshes and building any needed
SDFs before replication so the copies share the results.
```

