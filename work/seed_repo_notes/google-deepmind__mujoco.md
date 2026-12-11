# google-deepmind/mujoco (CPU MuJoCo + MJX)

- 분야: 범용 로봇 물리엔진. CPU(float64) 본체 + MJX(JAX, GPU/TPU)

## 속도 주장 (`doc/mjx.rst`, humanoid 1개 기준)
| 구현 | 장비 | 조건 | steps/s |
|---|---|---|---|
| CPU MuJoCo | Apple M3 Max | testspeed, 스레드 2×코어 | 650 K |
| CPU MuJoCo | AMD 3995WX (64코어) | 같음 | 1.8 M |
| MJX | A100 | batch 8192 | 950 K |
| MJX | TPU v5 8칩 | batch 16384 | 2.7 M |
- 단일 장면에서는 MJX가 MuJoCo보다 **10배 느림**(문서 명시)
- humanoid 수가 늘어 접촉이 많아지면 MJX가 CPU보다 더 빨리 느려짐
- MJX 문서: TPU는 sparse+Newton이 2~3배 빠르고, GPU는 dense가 대체로 유리

## MJX(JAX)의 방법
- `mjx/_src/scan.py::body_tree`: body를 tree 레벨·joint 유형으로 묶어 `vmap(f)` → 순차 tree 순회를 레벨 단위 병렬로
- 전체 `jit` + `vmap`
- 충돌은 branchless SAT → 큰 메시에 약함, 볼록 메시 약 32점 이하 권장

## 한계와 방향
- XLA에는 분기·동적 크기가 없어 접촉 많은 장면에 약함 → MJX-Warp(`mjx/mujoco/mjx/warp/`, 코드 생성 shim)로 이동 중
- 교훈: JAX(XLA)는 분기·가변 크기 문제에서 손으로 쓴 커널(Warp/CUDA)에 밀린다
