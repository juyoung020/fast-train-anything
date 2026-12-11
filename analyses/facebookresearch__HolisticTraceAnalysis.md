# facebookresearch/HolisticTraceAnalysis (HTA)

## 개요
PyTorch 프로파일러(Kineto)가 남긴 Chrome 트레이스 JSON을 여러 랭크 한꺼번에 pandas DataFrame으로 읽어 "왜 GPU가 놀고 있나"를 숫자로 답하는 분석기. 학습 스크립트를 고치지 않고 트레이스만으로 판단한다.

## 속도 주장
| 주장 | 출처 |
|---|---|
| 없음(분석 도구) | - |

## 기법
### 1. GPU 유휴 시간 분류 (`gpu-idle-time-taxonomy`)
- 병목: 런치·호스트 동기화. 위치: `hta/analyzers/breakdown_analysis.py::_analyze_idle_time_for_stream`
- 스트림별 정렬 후 `ts - prev_end_ts`를 유휴 간격으로, 런치 API 시각(`ts_runtime`)이 직전 커널 종료보다 늦으면 **host wait**(CPU가 큐를 못 채움), 아니면서 간격이 임계값보다 짧으면 **kernel wait**(런치 오버헤드), 나머지 other.
- 전체 유휴 = (마지막 끝-첫 시작) - 병합된 커널 구간 합. `merge_kernel_intervals`로 스트림 겹침 제거.
- 학습: RL 스텝에서 host wait가 크면 CUDA Graph·`.item()` 제거, kernel wait가 크면 융합.

### 2. 통신-계산 겹침 비율 (`comm-comp-overlap-ratio`)
```python
# 통신 +1/-1, 계산 +2/-2 → 누적합 3 = 겹침
status_df["running"] = status_df["status"].cumsum()
overlap = status_df[status_df["running"].eq(3)]
```
구간 이벤트를 정수 코드로 만들어 한 번의 정렬+누적합으로 겹침을 구하는 스윕 라인. 분모는 통신 시간.

### 3. 임계 경로 (`trace-critical-path-attribution`)
`critical_path_analysis.py::CPGraph`(networkx DiGraph). 간선 5종(연산자-커널, 중첩 의존, 런치 지연, 커널-커널 지연, 동기화 의존)에 시간 가중치. 최장 경로 위 간선을 분류해 BoundType(런치 오버헤드·데이터 로딩·CPU·GPU 계산·통신 바운드) 판정. `KERNEL_KERNEL_DELAY_THRESHOLD_US = 1500`.

### 4. 스트래글러 (`straggler-rank-detection`)
이터 평균의 1%보다 긴 nccl 커널 → 스트림별 마지막 → 랭크 간 편차 최대 조합의 **시작 시각**을 지표로. 블로킹 집합 통신은 같이 끝나니 늦게 시작한 랭크가 느린 랭크.

### 5. 커널 열 마이닝·런치 통계 (`kernel-sequence-mining`, `launch-delay-stats`)
correlation id로 cudaLaunchKernel(ExC)/MemcpyAsync/MemsetAsync와 GPU 커널을 조인, `runtime_cutoff=50us`, `launch_delay_cutoff=100us` 기준으로 짧은 커널·긴 런치 지연 집계.

### 6. 트레이스 파싱 (`streaming-trace-parse`)
ijson(yajl2_c) 스트리밍 + 랭크별 multiprocessing, 이름 문자열은 `TraceSymbolTable` 정수 id로 인코딩.

## 검증·측정
tests/data에 H100·MI250·CPU-only 실제 트레이스 고정. benchmarks/trace_load_benchmark.py로 로딩 속도.

## 반면교사
커널 duration 합으로 사용률 계산(겹침 이중 계산) — 반드시 구간 병합 후.

## 출처
- https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/breakdown_analysis.py
- https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/communication_analysis.py
- https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/critical_path_analysis.py
- https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/straggler.py
- https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/cuda_kernel_analysis.py
