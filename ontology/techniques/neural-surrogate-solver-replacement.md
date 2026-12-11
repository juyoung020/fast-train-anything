# 반복 풀이(XFoil 점성-비점성 결합)를 작은 MLP 로 대체, 결과 보장·C∞ 연속 (`neural-surrogate-solver-replacement`)

- 분류: `model-reduction`
- 병목: `iteration-count`, `tail-latency`, `wallclock-eval-cost`
- 사용 저장소: 3개

다른 이름: 고비용 점성 패널 풀이기(XFOIL)를 순수 NumPy MLP 대리모델(NeuralFoil) + 마할라노비스 신뢰도 게이트로 대체 / 고비용 해석기(xfoil)를 학습된 신경망 대리모델(neuralfoil)로 교체해 최적화 평가 / 반복 풀이(XFoil 점성-비점성 결합)를 작은 MLP 로 대체, 결과 보장·C∞ 연속

## 사례

### [jxjo/AirfoilEditor](../../analyses/jxjo__AirfoilEditor.md)

- 근거: [airfoileditor/model/neuralfoil_core/neuralfoil/core_api.py · get_aero_from_kulfan_parameters](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/neuralfoil_core/neuralfoil/core_api.py), [airfoileditor/model/neuralfoil_core/neuralfoil/core_api.py · _squared_mahalanobis_distance](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/neuralfoil_core/neuralfoil/core_api.py), [airfoileditor/model/nf_driver.py · Neuralfoil_Evaluator._build_data_set](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/nf_driver.py)
- 효과: claim: XFOIL 1~5 s 대비 T1 폴라 ~10 ms, T2 폴라 ~100 ms; source: README.md; conditions: 8+8 CST-Kulfan 파라미터, 순수 NumPy 추론, 대칭성 확보를 위한 정방향/반전 2회 평가 포함
- 학습에 쓰는 법: RL·형상 최적화 초기 탐색에서 비싼 물리 풀이기를 경량 MLP 대리모델로 교체하되 입력 잠재공간 마할라노비스 거리로 OOD 신뢰도를 함께 산출해 고충실도 폴백 기준으로 삼는다.
- 함정: 입력 분포 밖(OOD) 영역에서는 마할라노비스 거리 기반 신뢰도 필터(MIN_CONFIDENCE=0.5)로 저신뢰 점을 걸러내지 않으면 비물리적 cl/cd가 섞임
- 함정: 8개 CST 가중치 피팅이 앞전 곡률을 약간 뭉갤 수 있어 실속 부근(cl_max) 정밀 설계는 XFOIL 참조 검증이 필요함

```
y = net(x)
y[:, 0] = y[:, 0] - _squared_mahalanobis_distance(x) / (2 * _scaled_input_distribution["N_inputs"])
```

### [peterdsharpe/NeuralFoil](../../analyses/peterdsharpe__NeuralFoil.md)

- 근거: [neuralfoil/main.py · get_aero_from_kulfan_parameters.net (w @ x + b, swish)](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/neuralfoil/main.py), [README.md · Speed 표](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/README.md)
- 효과: claim: 같은 정확도에서 단일 ~30배, 배치 ~1000배; source: README.md; conditions: CPU, XFoil 해상도와 NF 모델 크기를 함께 변화
- 학습에 쓰는 법: RL 환경의 비싼 공력·접촉 반복 풀이를 학습된 MLP 로 바꾸면 비수렴이 없고 배치 벡터화가 된다.
- 함정: 분포 밖 형상에서 오차 — analysis_confidence 로 감시
- 함정: 큰 모델일수록 출력 '흔들림'이 커져 기울기 최적화에 불리할 수 있음(README)

```
def net(x):
    while len(layer_indices_to_iterate) != 0:
        i = layer_indices_to_iterate.pop(0)
        x = nn_params[f"net.{i}.weight"] @ x + np.reshape(nn_params[f"net.{i}.bias"], (-1, 1))
        if len(layer_indices_to_iterate) != 0:
            x = np.swish(x)
```

### [sandialabs/oso-airfoils](../../analyses/sandialabs__oso-airfoils.md)

- 근거: [runfiles/neuralfoil_wrapper_noprint.py · run (import neuralfoil as nf)](https://github.com/sandialabs/oso-airfoils/blob/e13e09db489caeaeabb33d84bd58042de5fea63f/runfiles/neuralfoil_wrapper_noprint.py), [runfiles/README.md · run_nf_*.json vs run_*.json](https://github.com/sandialabs/oso-airfoils/blob/e13e09db489caeaeabb33d84bd58042de5fea63f/runfiles/README.md)
- 효과: claim: neuralfoil 은 노트북에서 24–48 시간, xfoil 은 128+ 코어 필요; source: runfiles/README.md; conditions: N_k=8, N_pop=200
- 학습에 쓰는 법: RL·설계 최적화에서 느린 시뮬을 학습된 대리모델로 바꿔 탐색하고, 최종 후보만 원 시뮬로 확인한다.
- 함정: 대리모델 최적해는 고충실도로 재검증 필요(추정)

