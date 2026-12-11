# 추론 지연 제거를 위해 모듈 임포트 시 모든 대리모델 가중치(.npz)와 분포 통계를 메모리에 사전 적재 (`eager-npz-weight-preload`)

- 분류: `data-pipeline`
- 병목: `latency-bound`, `serialization`
- 사용 저장소: 1개

## 사례

### [jxjo/AirfoilEditor](../../analyses/jxjo__AirfoilEditor.md)

- 근거: [airfoileditor/model/neuralfoil_core/neuralfoil/core_api.py · _nn_parameters](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/neuralfoil_core/neuralfoil/core_api.py)
- 학습에 쓰는 법: 워커 프로세스나 평가 루프에서 소형 대리모델·테이블을 매 호출 디스크에서 읽지 않고 메모리에 상주시키되, 다중 모델 크기는 지연 캐싱(LRU)으로 기동비를 줄인다.
- 함정: 쓰지 않는 크기(xxsmall~xxxlarge 8종)까지 전부 즉시 로드하므로 프로세스 기동 시간과 RAM 점유가 불필요하게 늘어남(lazy cache가 더 유리할 수 있음)

```
_nn_parameters = {
    model_size: dict(np.load(parameter_file))
    for model_size, parameter_file in _nn_parameter_file_by_model_size.items()
}
```

