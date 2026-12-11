# 필요한 모드만 부분 고유해(subset_by_index/value) (`partial-eigensolve-subset`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sandialabs/sdynpy](../../analyses/sandialabs__sdynpy.md)

- 근거: [src/sdynpy/core/sdynpy_system.py · System.eigensolution (eigh(..., subset_by_index, subset_by_value))](https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/core/sdynpy_system.py)
- 학습에 쓰는 법: 최대 주파수 이하 모드만 구해 모달 좌표 시뮬의 사전 계산을 줄인다.

```
lam, phi = eigh(self.K, self.M, subset_by_index=num_modes, subset_by_value=maximum_frequency)
```

