# peterdsharpe/NeuralFoil

- 커밋 `98779410`, Python/NumPy, MIT, 별 520. XFoil 대체 MLP 익형 대리모델.
- relevance: core — "반복 풀이를 학습 근사로 대체" 교본, 같은 정확도 속도 비교의 모범.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| ~30x(단일), ~1000x(다점) vs XFoil, 같은 정확도 | README | CPU 미기재 |
| large: 1.3 ms/1회, 2.34 s/100k회; XFoil 73 ms, 42 min | README 표 | 100k 받음각 벡터화 |
| 정규화 | — | large 약 42.7k cases/s vs XFoil 약 40 cases/s (≈1077배) |

## 기법
### 1. 학습 대리모델 대체 (`neural-surrogate-solver-replacement`, `numpy-inference-no-framework`)
```python
x = nn_params[f"net.{i}.weight"] @ x + np.reshape(nn_params[f"net.{i}.bias"], (-1, 1))
x = np.swish(x)   # 마지막 층 제외
```
- 비수렴 없음, C∞ 연속, (입력×케이스) 행렬곱으로 배치.

### 2. 대칭 평균 추론 (`symmetry-averaged-inference`)
- 위아래 CST 교환·부호 반전 입력을 한 번 더 넣고 출력을 되돌려 `(y + y_unflipped)/2`. 추론 2배 대신 대칭 정확.

### 3. 분포 밖 신뢰도 (`ood-confidence-mahalanobis`)
- 신뢰도 로짓에서 마할라노비스 거리 보정 후 sigmoid → `analysis_confidence`.

### 4. 모델 크기 사다리 + 같은 정확도 벤치 (`model-size-ladder`, `matched-accuracy-benchmark`)
- 8단계(xxsmall~xxxlarge). `studies/speed_vs_xfoil_at_constant_accuracy/`가 XFoil 해상도와 함께 스윕.

## 검증
- `tests/test_invariants.py`: 대칭 익형 0°에서 CL·CM < 1e-14, 거울 항등식. 골든 값, 견고성.

## 반면교사
- README 스스로: 정확도 무시하면 속도 향상은 거저(거친 격자).

## 학습에 쓰는 법
- 공력 계수 계산이 병목인 비행 RL 환경: 대리 MLP를 GPU 배치 행렬곱으로, 신뢰도로 분포 밖 상태 감시, 대칭 평균으로 물리 불변량 보장.

## 출처
- https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/neuralfoil/main.py
- https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/README.md
- https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/benchmarking/speed_benchmark.py
- https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/tests/test_invariants.py
- https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/studies/speed_vs_xfoil_at_constant_accuracy/plot.py
