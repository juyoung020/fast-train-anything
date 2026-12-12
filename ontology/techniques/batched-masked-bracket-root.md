# 스테이션별 스칼라 근찾기를 배열로 묶음 — 64점 격자에서 부호변화 브래킷 (`batched-masked-bracket-root`)

- 분류: `vectorization`
- 병목: `iteration-count`, `python-overhead`
- 사용 저장소: 1개

다른 이름: 스테이션별 스칼라 근찾기를 배열로 묶음 — 64점 격자에서 부호변화 브래킷(비유도 흐름에 가장 가까운 근 선택) 후 수렴 안 된 원소만 active 마스크로 Illinois regula falsi 동시 갱신

## 사례

### [Setuav/PyThrust](../../analyses/Setuav__PyThrust.md)

- 근거: [pythrust/propeller/bem.py · solve_stations (grid / change / active 마스크 Illinois 루프)](https://github.com/Setuav/PyThrust/blob/2cf072e0457d9824e4ba0797fa828ce1e2243ae0/pythrust/propeller/bem.py)
- 학습에 쓰는 법: 환경마다 스칼라 Newton/브렌트를 돌리는 대신 브래킷 격자 + 마스크 regula falsi 로 배치 전체를 고정 형태 연산으로 풀면 GPU/벡터화 가능(분기 없음).
- 함정: 브래킷 없는 스테이션은 converged=False·NaN 으로 표시(예외 대신)
- 함정: 격자 64점 평가가 고정 선비용

```
grid = psi_low[:, None] + span[:, None] * (1.0 - 2.0 * _EDGE) * np.linspace(0.0, 1.0, _GRID_POINTS)[None, :]
...
for _ in range(_MAX_ITERATIONS):
    active = converged & (np.abs(b - a) > _PSI_TOLERANCE) & (fb != 0.0)
    if not active.any():
        break
    c = np.where(active, (a * fb - b * fa) / (fb - fa), b)
```

