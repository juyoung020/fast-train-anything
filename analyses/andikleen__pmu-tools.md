# andikleen/pmu-tools

## 개요
인텔 perf 이벤트 사전(jevents/ocperf) + toplev(TMA 계층 분석). 세대별 비율 파일(snb~ptl, spr/gnr 서버, adl P/E 코어 분리).

## 기법
- `topdown-microarch-analysis`: 레벨1 Frontend/Bad Spec/Backend/Retiring → Backend를 Memory(L1/L2/L3/DRAM)·Core(Divider·Ports)로. 신형은 PERF_METRICS 고정 카운터로 레벨1·2를 한 번에. 노드별 임계(Backend > 0.2 등). `--drilldown --only-bottleneck`.
- `counter-multiplex-vs-rerun`: 카운터 부족 시 그룹 분할 다중화 vs `--no-multiplex` 반복 실행.
- `perf-event-counter-groups`: split_groups.

## 학습에 쓰는 법
CPU 시뮬·데이터 전처리 프로세스에 `toplev -l2 --only-bottleneck -- python env_bench.py` → 병목 가지에 맞춰 대응.

## 출처
- https://github.com/andikleen/pmu-tools/blob/2568760ffc9394ddaa7a71f0c39930e780cf2dca/toplev.py
- https://github.com/andikleen/pmu-tools/blob/2568760ffc9394ddaa7a71f0c39930e780cf2dca/spr_server_ratios.py
