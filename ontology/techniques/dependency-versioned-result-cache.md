# 파라미터 그룹별 단조 버전(Watched)과 선언적 의존성(@mode) + 값 해시 디스크 캐시로 무관한 변경 시 재해석 생략 (`dependency-versioned-result-cache`)

- 분류: `data-pipeline`
- 병목: `preprocessing-cost`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [byuflowlab/flightlab](../../analyses/byuflowlab__flightlab.md)

- 근거: [flightlab/cache.py · Watched](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/cache.py), [flightlab/cache.py · mode](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/cache.py), [flightlab/cache.py · _disk_key](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/cache.py)
- 학습에 쓰는 법: 다학제 설계 최적화·대화형 탐색에서 질량·추진 등 비공력 파라미터 변경 시 값비싼 VLM·공력 재계산을 건너뛴다.
- 함정: @mode(*groups)에 실제로 읽는 그룹을 누락하면 오래된 캐시(stale)를 반환하며, 배열을 인플레이스 수정하면 touch() 또는 force=True를 호출해야 함
- 함정: 디스크 캐시는 pickle 직렬화를 사용하므로 신뢰된 로컬 환경에서만 사용해야 함

```
if _same(self._values.get(name), value):
    return  # no-op assignment does not invalidate anything
self._values[name] = value
object.__setattr__(self, "_version", _next_version())
```

