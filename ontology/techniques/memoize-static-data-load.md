# 정적 패키지 데이터 파싱을 메모이즈 (`memoize-static-data-load`)

- 분류: `data-pipeline`
- 병목: `serialization`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pysampling](../../analyses/the-dual-space__pysampling.md)

- 근거: [src/pysampling/algorithms/sobol.py · parse_file](https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/sobol.py)
- 학습에 쓰는 법: 환경 생성마다 읽는 공력표·지형·설정 파일은 프로세스당 한 번만 파싱해 캐시한다.

```
@cache
def parse_file(path_to_file):
    # The direction-number tables are static package data, so parsing the same
    # file is memoized -- otherwise every SobolSampling() re-reads ~1000 rows.
```

