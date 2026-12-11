# 반복 풀이(XFoil 점성-비점성 결합)를 작은 MLP 로 대체, 결과 보장·C∞ 연속 (`learned-surrogate-replacement`)

- 분류: `model-reduction`
- 병목: `iteration-count`, `tail-latency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

