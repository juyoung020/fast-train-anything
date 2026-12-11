# 최적화를 결과 보존형(graph·sync 제거·디버그 끔)과 결과 변경형(하위스텝·반복·충돌 빈도·형상 단순화)으로 나누고 후자는 수렴시킨 기준 run 과 지표로 검사 (`result-changing-opt-gate`)

- 분류: `measurement`
- 병목: `correctness-risk`, `measurement-error`
- 사용 저장소: 4개

다른 이름: 결과 변경형 최적화는 정확도로 판정 / 두 빌드 결과를 피크 대비 dBc 로 비교하는 정밀도 A/B / 장치·런타임·정밀도별 정확도(numerics.yaml)와 지연(perf.yaml)을 함께 기록 / 최적화를 결과 보존형(graph·sync 제거·디버그 끔)과 결과 변경형(하위스텝·반복·충돌 빈도·형상 단순화)으로 나누고 후자는 수렴시킨 기준 run 과 지표로 검사

## 사례

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- 근거: [benchmarks/_out/native_backend.md · max abs difference](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/benchmarks/_out/native_backend.md)
- 학습에 쓰는 법: 속도 표에 두 구현의 최대 절대 차이 열을 함께 둬 틀린 빠른 결과가 승리로 보고되지 않게.

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Choose an accuracy metric](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: 하위 스텝·반복 줄이기 전에 기준 run 을 만들어 두기

### [qualcomm/ai-hub-models](../../analyses/qualcomm__ai-hub-models.md)

- 근거: [src/qai_hub_models/models/yolov11_det/numerics.yaml · device_metrics](https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/numerics.yaml), [src/qai_hub_models/models/yolov11_det/perf.yaml · performance_metrics](https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/perf.yaml)
- 학습에 쓰는 법: 양자화·저정밀 같은 결과 변경형 최적화는 속도와 정확도를 같은 표에 남긴다

```
- device: Samsung Galaxy S25  partial_metric: 46.1  precision: PRECISION_FLOAT  runtime: RUNTIME_TFLITE
- device: Samsung Galaxy S25  partial_metric: 37.2  precision: PRECISION_W8A8   runtime: RUNTIME_TFLITE
```

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- 근거: [benchmarks/precision_ab.py · capture / compare](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/precision_ab.py)
- 학습에 쓰는 법: 정밀도를 낮추는 최적화는 같은 장면 결과를 저장해 피크 대비 오차로 판정
- 함정: 노트북 GPU 벽시계는 빌드 사이 수 % 흔들림 — 그보다 큰 차이만 의미(파일 주석)

