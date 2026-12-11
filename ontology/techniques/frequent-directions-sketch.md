# 기울기를 스트리밍으로 받아 frequent directions 스케치(메모리 dim 열) (`frequent-directions-sketch`)

- 분류: `memory-layout`
- 병목: `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mathLab/ATHENA](../../analyses/mathLab__ATHENA.md)

- 근거: [athena/active.py · ActiveSubspaces._frequent_directions](https://github.com/mathLab/ATHENA/blob/bfd14a1bdad66bfac8b34164ee5603bdbf74bdad/athena/active.py)
- 학습에 쓰는 법: 롤아웃마다 나오는 기울기·특징을 저장하지 않고 주성분 방향만 온라인으로 추적한다.
- 함정: 기울기마다 SVD 를 해서 연산량은 줄지 않음 — 메모리 절약용

```
s = np.array([next(gradients) for _ in range(self.dim)]).T
for grad in gradients:
    evects, sigma = np.linalg.svd(s, full_matrices=False)[:2]
    s = np.dot(evects, np.sqrt(np.diag(sigma**2) - (sigma[-1]**2) * np.eye(self.dim)))
    s[:, -1] = grad
```

