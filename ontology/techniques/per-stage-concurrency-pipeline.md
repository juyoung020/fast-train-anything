# 워커 프로세스마다 전체 파이프라인을 도는 대신 단계별로 동시성을 따로 주는 스레드 비동기 파이프라인, 배치는 맨 끝에서 (`per-stage-concurrency-pipeline`)

- 분류: `preprocessing-reduction`
- 병목: `dataloader-stall`, `gpu-idle`, `preprocessing-cost`, `serialization`
- 사용 저장소: 1개

## 사례

### [facebookresearch/spdl](../../analyses/facebookresearch__spdl.md)

- 근거: [docs/source/migration/paradigm_shift.rst · Concurrency Structure](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/migration/paradigm_shift.rst), [src/spdl/pipeline/_builder.py · PipelineBuilder](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/src/spdl/pipeline/_builder.py)
- 효과: claim: 그림 예시에서 배치가 GPU 에 2배 넘게 자주 도착; source: docs/source/migration/paradigm_shift.rst; conditions: 단계 동시성 6·3 vs 프로세스 4 예시 그림
- 학습에 쓰는 법: 디코딩·증강·collate 를 단계로 나누고 비싼 단계에만 동시성을 더 준다
- 함정: 단계 함수가 스레드 안전해야 함(HF tokenizers 는 GIL 은 풀지만 스레드 안전하지 않음 → 스레드 로컬 인스턴스)
- 함정: 처리량은 함수가 GIL 을 푸는지에 달림

```
Whereas SPDL parallelizes the pipeline stage-by-stage, using different concurrency.
The concurrency of each stage is configured independently, so an expensive stage
can be given more concurrency than a cheap one.
... Batches reach the GPU more than twice as often in the SPDL pipeline.
```

