# Read large JSON traces with a C-backend streaming parser (ijson yajl2_c) and per-rank multiprocessing (`streaming-trace-parse`)

- Category: `data-pipeline`
- Bottleneck: `memory-capacity`, `serialization`
- Repositories: 1

## Cases

### [facebookresearch/HolisticTraceAnalysis](../../analyses/facebookresearch__HolisticTraceAnalysis.md)

- Evidence: [hta/common/trace_parser.py · _auto_detect_parser_backend, _parse_trace_events_ijson_batched](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/common/trace_parser.py), [hta/common/trace.py · Trace.parse_traces (use_multiprocessing)](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/common/trace.py)
- Use in training: When building analysis tools for long training profiles (several GB), encode string names as symbol-table integers to save memory
- Pitfalls: If the ijson backend is not yajl it is pure Python and slower, so falls back to json

