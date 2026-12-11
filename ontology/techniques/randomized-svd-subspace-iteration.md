# 무작위 QB 분해(RQB) + 거듭제곱 반복 / 무작위 압축 DMD (`randomized-svd-subspace-iteration`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: Halko 무작위 SVD + 부분공간 반복 / 상관행렬(스냅숏 법) POD / 무작위 QB 분해(RQB) + 거듭제곱 반복 / 무작위 압축 DMD

## 사례

### [PyDMD/PyDMD](../../analyses/PyDMD__PyDMD.md)

- 근거: [pydmd/utils.py · compute_rqb(power_iters, oversampling)](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/utils.py), [pydmd/rdmd.py · RDMD](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/rdmd.py), [pydmd/cdmd.py · CDMD(compression_matrix='uniform'|'sparse'|'normal'|'sample')](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/cdmd.py)
- 학습에 쓰는 법: 고차원 상태(영상·유동장) 시계열은 무작위 압축 후 DMD 로 저차 동역학을 뽑아 모델 기반 RL 사전 모델로 쓴다.
- 함정: 압축 DMD 는 압축된 X 로 연산자를 만들고 모드는 압축 안 된 Y 로 복원(compute_operator(compressedX, compressedY, nonCompressedY))

### [mathLab/EZyRB](../../analyses/mathLab__EZyRB.md)

- 근거: [ezyrb/reduction/pod.py · POD._rsvd, POD._corrm](https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/reduction/pod.py)
- 학습에 쓰는 법: 스냅숏 수 ≪ 자유도면 상관행렬(n_snap×n_snap) 고유분해, 둘 다 크면 무작위 SVD.
- 함정: save_memory=True 상관행렬은 이중 파이썬 루프라 매우 느림 — 메모리와 시간 맞교환

```
Omega = np.random.rand(X.shape[1], omega_rank)
Y = np.dot(X, Omega); Q = np.linalg.qr(Y)[0]
for _ in range(self.subspace_iteration): ...
B = np.dot(Q.T.conj(), X)
```

