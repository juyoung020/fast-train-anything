# 측정 루프와 별도 스레드에서 전력·클록을 20ms마다 샘플해 각 반복을 클록에 귀속(반복별 동기화 없이) (`background-telemetry-sampler`)

- 분류: `measurement`
- 병목: `gpu-idle`, `measurement-error`
- 사용 저장소: 1개

## 사례

### [stas00/ml-engineering](../../analyses/stas00__ml-engineering.md)

- 근거: [compute/accelerator/benchmarks/mamf-finder.py · benchmark_mm._sample_loop, measure_boost_burst](https://github.com/stas00/ml-engineering/blob/7b17635e552bbdb6625509951bd1f8afc9900676/compute/accelerator/benchmarks/mamf-finder.py)
- 학습에 쓰는 법: 학습 처리량 로그에 GPU 전력·클록을 같이 남겨 전력 제한으로 인한 감속을 구분
- 함정: GPU 이벤트 시간창을 호스트 타임라인에 투영할 때 마지막 end 이벤트를 동기화 시각에 고정

