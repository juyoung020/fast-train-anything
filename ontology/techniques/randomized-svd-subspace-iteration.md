# 오버샘플링 + 거듭제곱 반복 q회의 병렬 무작위 SVD로 r개 모드만 계산 (`randomized-svd-subspace-iteration`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 5개

다른 이름: Halko 무작위 SVD + 부분공간 반복 / 상관행렬(스냅숏 법) POD / 무작위 QB 분해(RQB) + 거듭제곱 반복 / 무작위 압축 DMD / 무작위 SVD(Halko)로 저차 기저 추출 / 무작위 범위 탐색(멱반복 옵션)으로 저랭크 기저 / 오버샘플링 + 거듭제곱 반복 q회의 병렬 무작위 SVD로 r개 모드만 계산

## 사례

### [ArnauMiro/pyLowOrder](../../analyses/ArnauMiro__pyLowOrder.md)

- 근거: [pyLOM/vmmath/src/svd.c · drandomized_svd (r, q, seed)](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/vmmath/src/svd.c), [pyLOM/POD/wrapper.py · run(method='randomized', r, q=3, seed)](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/POD/wrapper.py)
- 학습에 쓰는 법: 관측·잠재 공간 차원축소에서 상위 r개 모드만 필요하면 전체 SVD 대신 무작위 스케치로 비용을 줄인다
- 함정: seed=-1이면 실행마다 결과가 달라진다(재현성 위해 고정)

### [PyDMD/PyDMD](../../analyses/PyDMD__PyDMD.md)

- 근거: [pydmd/utils.py · compute_rqb(power_iters, oversampling)](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/utils.py), [pydmd/rdmd.py · RDMD](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/rdmd.py), [pydmd/cdmd.py · CDMD(compression_matrix='uniform'|'sparse'|'normal'|'sample')](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/cdmd.py)
- 학습에 쓰는 법: 고차원 상태(영상·유동장) 시계열은 무작위 압축 후 DMD 로 저차 동역학을 뽑아 모델 기반 RL 사전 모델로 쓴다.
- 함정: 압축 DMD 는 압축된 X 로 연산자를 만들고 모드는 압축 안 된 Y 로 복원(compute_operator(compressedX, compressedY, nonCompressedY))

### [dynamicslab/pysensors](../../analyses/dynamicslab__pysensors.md)

- 근거: [pysensors/basis/_svd.py · SVD(TruncatedSVD, algorithm="randomized")](https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/basis/_svd.py)
- 학습에 쓰는 법: 큰 스냅샷 행렬(시뮬 상태 기록)에서 POD 기저를 전체 SVD 없이 얻어 축소 관측·축소 모델에 쓴다.
- 함정: 무작위라 seed 고정 없으면 기저·센서 결과가 실행마다 달라질 수 있음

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

### [pymor/pymor](../../analyses/pymor__pymor.md)

- 근거: [src/pymor/algorithms/rand_la.py · RandomizedRangeFinder](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/rand_la.py)
- 학습에 쓰는 법: 큰 스냅샷 행렬의 기저를 O(mnk) 로 근사해 ROM·정책 압축 전처리 비용을 줄인다.
- 함정: 특이값 감쇠가 느리면 power_iterations 필요(수반 연산자 요구)

