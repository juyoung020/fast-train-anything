# microsoft/dion

## 개요
분산 학습용 직교화 옵티마이저(Muon, NorMuon, Dion, Dion2, Dion3) 실전 구현. PyTorch 2.7+ DTensor(FSDP2·TP) 기반. 핵심 축 3가지: (1) 샤딩된 행렬을 all-to-all 로 모아 랭크마다 다른 행렬 묶음을 통째로 직교화(메가배치), (2) 직교화 자체를 Triton 대칭-GEMM 커널·Polar Express 계수·AOL 사전 스케일로 가속, (3) Dion 계열은 행렬을 줄인 뒤(저랭크/상위 α 행) 직교화하고 오차 피드백으로 손실 보완. 옵티마이저 스텝 CUDA Graph 래퍼까지 포함.

## 속도 주장
| 주장 | 조건 | 출처 |
|---|---|---|
| rank_fraction=0.25 가 3B 에서 full-rank 와 거의 동등 | 품질 주장 | README.md |
| 그래프 캡처로 수십 ms 호스트 디스패치 → launch 1회 | 샤딩 스텝, 수B 규모 | dion/cuda_graph.py docstring |

## 기법
### 1. 대칭 Gram 절반 계산 Triton 커널 (symmetric-gram-half-compute)
```python
skip_block_above_diag = (LOWER_UPPER != 0) and (m_idx + BLOCK_SIZE_M <= n_idx)
if skip_block_below_diag or skip_block_above_diag: return
a_ptrs  = A_ptr + (offs_m[:, None]*a_stride_r + offs_k[None, :]*a_stride_c)
at_ptrs = A_ptr + (offs_k[:, None]*a_stride_c + offs_n[None, :]*a_stride_r)  # 전치 = stride 교환
for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)):
    accumulator = tl.dot(a, at, accumulator, input_precision=INPUT_PRECISION)  # fp32 누산
tl.store(c_ptrs, output, mask=c_mask); tl.store(c_ptrs_t, output.T, mask=c_mask_t)
```
- 타일: BM∈{64,128}, BN∈{64,128,256}, BK∈{64,128}, (stages,warps)∈{(3,4),(3,8),(4,4)}, BM/BN 비 ≤2 로 제한해 autotune. GROUP_SIZE_M=8 swizzle2d 로 L2 재사용.
- ns_line_2 는 C = α·A·Aᵀ + β·A 를 에필로그에서 융합(A 가 대칭이므로 A@A = A@Aᵀ). ns_line_3 은 C = a·X + B@X 융합.
- 버퍼 A,B,C 를 미리 할당하고 `X, C = C, X` 로 참조만 교환 — 반복마다 할당·복사 없음.
- 함정: fp32 입력에서는 Triton 내부 리덕션 트리가 cuBLAS 보다 오차가 커서 테스트가 5배 여유를 둠.

### 2. Polar Express 계수 / AOL 사전 스케일 (polar-express-per-iteration-coefficients, gram-prescale-skip-iteration)
- 반복마다 다른 (a,b,c). 노름 정규화에 안전계수 1.02.
- tall 행렬은 전치 대신 XᵀX 와 오른쪽 곱.
- fast 판: 첫 Gram 의 행 절대합으로 rsqrt 스케일 → Gram 을 s_i s_j 로 재스케일해 재사용 → 4회 반복.

### 3. 메가배치 all-to-all 직교화 (all-to-all-megabatch-unshard) + 제너레이터 비동기 (generator-async-comm-overlap)
- 같은 형상 행렬 N개를 world_size 배수로 패딩 → stack+unflatten → all_to_all(async) → yield → 전체 행렬 NS → 다시 all_to_all.
- AsyncRuntime 이 여러 AsyncTask(제너레이터)를 max_concurrent_tasks 만큼 돌려, 한 배치의 통신 대기 중 다른 배치 계산.

### 4. CUDA Graph 옵티마이저 래퍼 (cuda-graph-capture, device-tensor-hyperparams)
- warmup_steps 이후 inner.step() 캡처, 캡처 직후 replay 1회(안 하면 한 스텝 누락).
- group["lr"] 자체가 장치 텐서 — torch 스케줄러가 그래프 밖에서 제자리 갱신.
- AdamW step 카운터도 장치에서 `_foreach_add_` 후 `_fused_adamw_`.
- 함정 다수(lr 외 스칼라는 박힘, set_to_none=False, grad None 파라미터 영구 제외, NCCL 그래프 release()).

### 5. Dion2 부분행렬 선택 + 오차 피드백 (submatrix-selection-error-feedback), Dion 저랭크 DP 동기화 (low-rank-compressed-dp-sync)
- 행 노름 topk(sorted=False)로 k=ceil(α·n) 행만 직교화·통신. k 고정이라 그래프 친화.
- Dion: PowerSGD 처럼 저랭크 인수만 all-reduce → 모멘텀 decoupled, 체크포인트 전 동기화 필요.

## 검증·측정
- tests/test_newton_shulz.py: numpy float64 참조 대비 오차 비교, int64 오프셋 회귀 프로브.
- tests/test_cuda_graph.py: eager vs replay 비트 일치.
- benchmark/benchmark_newton_shultz.py: FLOP=4m²n+2m³ 로 TFLOPS.

## 반면교사
- int32 포인터 오프셋 곱 오버플로(큰 배치) — 고친 뒤 옛 버그를 프로브로 남겨 검증기 검증.
- 그래프에 스케줄 걸린 float 하이퍼파라미터가 조용히 고정되는 문제 — 래퍼가 늦은 opt-in 은 예외로 막음.

## 출처
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/newton_schulz_triton.py
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/polar_express.py
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/megabatch_base.py
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/opt_utils.py
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/cuda_graph.py
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/scalar_opts.py
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/dion2.py
- https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/README.md
