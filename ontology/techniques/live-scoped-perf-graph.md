# 범위 타이머 그래프 + 오래 걸리는 구간(5 s 넘음)을 실행 중 바로 출력 (`live-scoped-perf-graph`)

- 분류: `measurement`
- 병목: `developer-time`
- 사용 저장소: 1개

## 사례

### [idaholab/moose](../../analyses/idaholab__moose.md)

- 근거: [framework/src/utils/PerfGraph.C · PerfGraph::PerfGraph (_live_print_time_limit)](https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/src/utils/PerfGraph.C)
- 학습에 쓰는 법: 긴 학습·시뮬 단계별 시간을 계층으로 모으고, 멈춘 듯한 구간을 실행 중에 알린다.

