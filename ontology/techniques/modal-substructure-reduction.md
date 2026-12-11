# Guyan·Craig-Bampton·모드 절단으로 자유도 축소 (`modal-substructure-reduction`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sandialabs/sdynpy](../../analyses/sandialabs__sdynpy.md)

- 근거: [src/sdynpy/core/sdynpy_system.py · System.reduce_guyan](https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/core/sdynpy_system.py), [src/sdynpy/core/sdynpy_system.py · System.reduce_craig_bampton](https://github.com/sandialabs/sdynpy/blob/6239a0a541380df4074d2b715bf8a33516d6e1ce/src/sdynpy/core/sdynpy_system.py)
- 학습에 쓰는 법: 유연체·구조 시뮬을 RL 환경에 넣을 때 경계 자유도+몇 개 내부 모드만 남긴 축소 모델로 스텝 비용을 줄인다.
- 함정: Guyan 은 정적 축소라 고주파 동특성 손실. Craig-Bampton 은 고정경계 모드 수가 정확도를 정함

```
T_guyan = np.concatenate((I_a, -np.linalg.solve(K_dd, K_da)), axis=0)
lam, Phi_ii = eigh(K_ii, M_ii, subset_by_index=[0, int(num_fixed_base_modes) - 1])
```

