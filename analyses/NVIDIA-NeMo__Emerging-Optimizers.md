# NVIDIA-NeMo/Emerging-Optimizers

## 개요
NVIDIA NeMo 팀의 "행렬 전처리·직교화" 옵티마이저 연구 라이브러리. Muon 계열(Muon, AdaptiveMuon, PolarGrad, Scion, Spel, Aurora, MOP), Shampoo/SOAP(v3, KL-Shampoo), PSGD, 리만 옵티마이저, 스칼라 옵티마이저(Adam·Lion·AdEMAMix·LaProp 등). 성능 관점의 핵심은 Triton SYRK 커널(TMA + warp specialization), TP 지원 Newton-Schulz, SOAP 고유기저의 저비용 갱신, 그리고 정밀도 함정 문서(primer).

## 속도 주장
저장소 차원의 수치 주장 없음(벤치 스크립트만 제공).

## 기법
### 1. SYRK 커널 (symmetric-gram-half-compute, tma-descriptor-warp-specialized-loop)
```python
IS_ABOVE_DIAG = pid_m * TILE_M + TILE_M <= pid_n * TILE_N
if IS_ABOVE_DIAG: return
tl.assume(pid_m >= 0); tl.assume(pid_n >= 0)
for k in tl.range(num_tiles_k, warp_specialize=WARP_SPECIALIZE):
    x = a_desc.load([offs_row, offs_k]); y = a_t_desc.load([offs_col, offs_k])   # TMA
    acc = tl.dot(x, y.T, acc=acc)                                                # fp32 누산
if beta != 0.0: acc = beta * c_desc.load(...).to(tl.float32) + acc               # 에필로그 융합
d_desc.store([offs_row, offs_col], d); d_t_desc.store([offs_col, offs_row], d.T)  # 거울
```
- 탐색 공간: TILE_M/N/K ∈ {64,128,256}, GROUP_SIZE_M ∈ {2,4,8}, warps {4,8}, stages {2,3,4}; prune_configs_by 로 무효 설정 사전 제거, 작은 행렬 전용 커널 따로.
- TMA 16바이트 정렬 조건 불충족 시 자동 폴백.

### 2. Newton-Schulz 유틸 (polar-express-per-iteration-coefficients, tensor-parallel-newton-schulz)
- 계수 세트: simple/quintic/polar_express/cans/aol/deepseekv4/custom, 반복 모드 cycle·repeat_last·repeat_penultimate.
- TP: duplicated(all_gather 후 각자 전체 계산, 자기 조각만 반환) vs distributed(짧은 차원 샤딩 + 노름 all_reduce).
- precision="medium" 이면 bf16 로 명시 변환해 NS 수행.

### 3. SOAP v3 (warm-started-eigenbasis-power-iteration, matmul-precision-scoped, eigh-fp64-fallback)
- 첫 스텝 eigh 로 시드, 이후 `Q = qr(L @ Q).Q` 1회. 고유값은 `(QᵀL * Qᵀ).sum(-1)` 로 대각만.
- 크로네커 인자 누적은 fp32 "high", 고유값 추출은 "highest".
- primer: 7자릿수 스펙트럼에서 TF32 로 diag(QᵀLQ) 를 구하면 꼬리 고유값이 망가져 기울기 스파이크.

### 4. 층 단위 분산 옵티마이저 (round-robin-param-compute-allgather)
primer 문서: 원소 단위 ZeRO 는 Muon 에 부적합 → 층별 소유 + 가변 all_gatherv. Megatron Core layer_wise_optimizer.py.

## 검증·측정
- 참조 구현 대조(tests/soap_reference.py, contrib/muown_reference.py), 수렴 테스트(tests/convergence), L0/L1 CI, codecov.
- benchmarks/ 에 NS 품질·속도, SYRK, SOAP 벤치.

## 반면교사
- bf16 파라미터 + fp32 옵티마이저 상태를 load_state_dict 하면 상태가 bf16 로 캐스팅돼 다음 step 에서 dtype 오류(README Pitfalls).
- TF32 기본값으로 고유값 계산.

## 출처
- https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/triton_kernels/syrk.py
- https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/orthogonalized_optimizers/muon_utils.py
- https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/utils/eig.py
- https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/shampoo/soap_v3.py
- https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/docs/primer/gradient_spike/tf32-eigval-precision-loss.md
- https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/docs/primer/layerwise-distributed-optimizer.md
