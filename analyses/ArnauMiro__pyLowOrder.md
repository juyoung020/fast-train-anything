# ArnauMiro/pyLowOrder

commit `613ffcfb78cf0661c4c8d73ae6b0d643d658a09c` · MIT · Python/Cython/C(MPI, LAPACK/MKL, FFTW), cupy · relevance: core

## 개요
BSC의 대규모 병렬 ROM 라이브러리 pyLOM. POD·DMD·SPOD(병렬 C 커널), NN 대리모델(VAE, GNS, PINN, KAN, SHRED, 확산), 익형 형상 최적화 RL 환경. README: "All pyLOM modules are GPU-enabled", 논문 "Toward a GPU-enabled billionaire SVD".

## 속도 주장
저장소엔 수치 없음(논문 참조).

## 기법
1. **TSQR 트리 리덕션 (tsqr-tree-reduction, 새 기법)** — `pyLOM/vmmath/src/qr.c` `dtsqr`: 각 랭크 로컬 QR → R(n×n)을 `log2(next_power)` 단계로 MPI_Send/Recv 병합 → Q 갱신 역전파. `svd.c` `dtsqr_svd`: R의 n×n SVD 후 `Ui = Qi·Ur`. 통신량이 행 수와 무관.
2. **병렬 무작위 SVD (randomized-svd-subspace-iteration, 새 기법)** — `drandomized_svd(…, r, q, seed)`, POD `method='randomized'`, 기본 q=3.
3. **에너지 절단 (energy-truncation-rank, 새 기법)** — `POD.truncate`: r<1이면 잔차 기준, r≥1이면 개수.
4. **GPU 선택·예열 (gpu-context-warmup, 새 기법)** — `utils/gpu.py` `gpu_device(rank%gpu_per_node)`, `gpu_warmup` 작은 matmul/QR/SVD.
5. **계측 (layered-profiling)** — `@nvtxp` NVTX 범위, `@cr` 채널 타이머(호출 수, min, max, 합)를 MPI 리듀스.

## 학습에 쓰는 법
대규모 스냅샷/롤아웃 행렬 차원축소를 다중 노드로, 대리모델 입력 압축, GPU 측정 전 예열, 함수 단위 계측.

## 출처
- https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/vmmath/src/qr.c
- https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/vmmath/src/svd.c
- https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/POD/wrapper.py
- https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/utils/gpu.py
- https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/utils/cr.py
