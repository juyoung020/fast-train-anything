# 모델에서 뽑은 연산자 목록으로 필요한 커널만 등록·링크(바이너리 축소) (`selective-op-build`)

- 분류: `codegen`
- 병목: `developer-time`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [pytorch/executorch](../../analyses/pytorch__executorch.md)

- 근거: [docs/source/kernel-library-selective-build.md · High Level Architecture](https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/docs/source/kernel-library-selective-build.md)
- 효과: claim: 코어 라이브러리 약 50kB(연산자·위임 없이); source: docs/source/kernel-library-selective-build.md; conditions: 커널 라이브러리 미포함
- 학습에 쓰는 법: 배포 정책 바이너리는 실제 쓰는 연산 커널만 링크

```
1. For each of the models we plan to run, we extract op info from it ...
2. An op info aggregator will collect these model op info and merge them
3. A kernel resolver ... makes a decision on which kernels to be registered
```

