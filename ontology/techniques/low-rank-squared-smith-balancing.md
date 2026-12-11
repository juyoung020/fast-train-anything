# 저랭크 제곱 Smith 반복 + SVD 절단으로 그라미안 계산, 균형 절단 ROM (`low-rank-squared-smith-balancing`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ImperialCollegeLondon/sharpy](../../analyses/ImperialCollegeLondon__sharpy.md)

- 근거: [sharpy/rom/utils/librom.py · low_rank_smith](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/rom/utils/librom.py), [sharpy/rom/utils/librom.py · balreal_iter](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/rom/utils/librom.py), [sharpy/rom/utils/librom.py · balfreq (주파수 제한 균형, Gauss-Legendre 가중)](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/rom/utils/librom.py)
- 학습에 쓰는 법: 선형화된 큰 공탄성/유동 모델을 수십 상태의 ROM 으로 줄여 RL 환경 스텝이나 MPC 예측 모델로 쓴다.
- 함정: SVD 없는 Smith 는 행렬이 기하급수로 커짐(코드가 NameError 로 막음)
- 함정: 수렴 판정 'Zk'(증분 최대값) 는 싸지만 'res'(잔차) 보다 느슨

```
Zright = np.dot(AT, Zk)
AT = np.dot(AT, AT)          # 제곱 Smith: A^(2^k)
Zk = np.concatenate((Zk, Zright), axis=1)
U, sv, Vh = scalg.svd(Zk, full_matrices=False)   # cheap SVD truncation
Zk = np.dot(Ut, np.diag(svt))
```

