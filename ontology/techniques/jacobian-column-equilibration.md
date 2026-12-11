# 야코비안 열 노름으로 수치 좌표 평형화(단조 감소 계수) (`jacobian-column-equilibration`)

- 분류: `convergence-control`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [turbo-sim/pysolver_view](../../analyses/turbo-sim__pysolver_view.md)

- 근거: [src/pysolver_view/roots/solvers/scaling.py · JacobianScaling.update](https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/src/pysolver_view/roots/solvers/scaling.py)
- 학습에 쓰는 법: 물리 단위가 크게 다른 변수(온도 K·압력 Pa)를 같이 푸는 내부 뉴턴/LM 풀이(트림, 암시적 적분)의 반복 수를 줄인다.
- 함정: 로그 공간에서 열 노름 계산(오버/언더플로 방지), 계수는 [sqrt(eps), 1/sqrt(eps)] 로 제한
- 함정: 기준은 첫 야코비안의 열 노름 중앙값, 이후 최대값만 갱신해 계수가 다시 커지지 않음(진동 방지)

```
self._largest_log_norm = np.maximum(self._largest_log_norm, log_norms)
self.factors[known] = np.exp(np.clip(
    self._reference_log_norm - self._largest_log_norm[known],
    -log_limit, log_limit))
```

