# 대형 JSON 트레이스를 C 백엔드 스트리밍 파서(ijson yajl2_c)와 랭크별 다중 프로세스로 읽기 (`streaming-trace-parse`)

- 분류: `data-pipeline`
- 병목: `memory-capacity`, `serialization`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [facebookresearch/HolisticTraceAnalysis](../../analyses/facebookresearch__HolisticTraceAnalysis.md)

- 근거: [hta/common/trace_parser.py · _auto_detect_parser_backend, _parse_trace_events_ijson_batched](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/common/trace_parser.py), [hta/common/trace.py · Trace.parse_traces (use_multiprocessing)](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/common/trace.py)
- 학습에 쓰는 법: 긴 학습 프로파일(수 GB) 분석 도구를 만들 때 문자열 이름은 심볼 테이블 정수로 인코딩해 메모리 절감
- 함정: ijson 백엔드가 yajl이 아니면 순수 파이썬이라 더 느려 json으로 되돌림

