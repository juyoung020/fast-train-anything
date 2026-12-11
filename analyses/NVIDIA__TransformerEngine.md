# NVIDIA/TransformerEngine (저정밀 레시피 부분)

## 개요
FP8/FP4 학습 라이브러리. 이 분석은 양자화·스케일링 레시피와 그 커널에 한정(어텐션·GEMM 은 area_01). `transformer_engine/common/recipe/__init__.py` 에 레시피 6종: DelayedScaling, Float8CurrentScaling, MXFP8BlockScaling, Float8BlockScaling, NVFP4BlockScaling, CustomRecipe.

## 속도 주장
저장소 README 의 특정 수치는 이 기록에서 다루지 않음(레시피 코드 중심).

## 기법
### 1. 지연 스케일링 (`delayed_scaling.cu`)
- 텐서별 amax 이력(기본 1024)을 굴리고 max 또는 most_recent 로 amax 결정, scale=(FP8_MAX/amax)/2^margin.
- 모든 텐서를 `kernel_bulk` 하나로(grid=텐서 수), 파라미터는 상수 메모리 한도(32KB)에 맞춰 묶어 발사.
- HYBRID: 순전파 E4M3(448), 역전파 E5M2.

### 2. amax 동기화 1회 (`pytorch/quantization.py`)
```python
contiguous_amax = torch.cat(amax_buffer)
cls.reduce_tensor_across_group_op_max(contiguous_amax, group)
tex.fused_amax_and_scale_update_after_reduction(...)
```
층마다 all-reduce 하지 않고 한 버퍼로 묶어 통신·커널 1회. 사용자 함수 amax 알고리즘을 주면 비융합 경로로 떨어진다.

### 3. MXFP8 / NVFP4 블록 스케일
- MXFP8: 32원소마다 E8M0. 행·열 방향본을 모두 원본에서 양자화(전치 재사용 시 이중 양자화 오차).
- NVFP4: 16원소 E4M3 + 텐서 FP32 2단. 가중치는 16x16 2D 블록(전치해도 같은 스케일). 기울기 확률적 반올림(Philox, 라운드 수 빌드 상수), 입력·기울기 16x16 RHT. 4over6(블록마다 4/6 매핑 후보 비교)은 RL·후학습용.

### 4. 양자화+전치 융합 커널 (`cast/nvfp4/quantize_transpose_nvfp4.cuh`)
128x128 청크를 64x64 타일로, TMA `cp_async_bulk_tensor_2d_global_to_shared` + `mbarrier_arrive_expect_tx` 다중 버퍼. 입력을 한 번 읽어 amax·행방향·열방향 양자화본과 스케일을 모두 씀.

### 5. 마이크로배치 가중치 캐시 (`pytorch/module/linear.py`)
`update_ws = is_first_microbatch is None or is_first_microbatch` — 기울기 누적 중 가중치 양자화는 첫 마이크로배치에서만. CUDA Graph 용 장치 플래그 `skip_fp8_weight_update`.

## 학습에 쓰는 법
- FP8 학습: 지연 스케일링으로 스텝 내 동기화 없이, amax 동기화는 한 버퍼·1회.
- PPO 처럼 같은 가중치로 여러 미니배치를 돌면 가중치 변환은 한 번만(전처리 줄이기).
- 양자화 전처리는 원본 1회 읽기 융합 커널로 — GEMM 사이 GPU 유휴 감소.

## 검증·측정
`tests/pytorch/test_recipe.py`(레시피 수치), `test_custom_recipe.py`. `benchmarks/benchmark_rht_cast_swizzle_fusion.py` 로 융합 대 비융합.

## 반면교사
사용자 정의 amax 함수 → 비융합 갱신으로 텐서마다 커널.

## 출처
- https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/recipe/__init__.py
- https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/recipe/delayed_scaling.cu
- https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/pytorch/quantization.py
- https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/cast/nvfp4/quantize_transpose_nvfp4.cuh
- https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/cast/nvfp4/core_nvfp4.cuh
- https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/pytorch/module/linear.py
