# NVIDIA/Megatron-LM — 대규모 트랜스포머 학습 (Megatron Core)

## 개요
TP·SP·PP(인터리브 1F1B)·EP·CP와 분산 옵티마이저를 조합하는 사실상의 업계 표준. 핫패스는 `megatron/core/tensor_parallel/layers.py`(통신·GEMM 순서), `distributed/param_and_grad_buffer.py`(버킷 통신), `pipeline_parallel/schedules.py`(스케줄), `transformer/moe/token_dispatcher.py`.

## 속도 주장
| 모델 | 시스템 | 정밀도 | Tokens/s/GPU | TFLOPs/s/GPU |
|---|---|---|---|---|
| DeepSeek-V3 | GB300×256 | MXFP8 | 6,288 | 1,636 |
| DeepSeek-V3 | GB200×256 | MXFP8 | 4,912 | 1,277 |
| Qwen3-235B-A22B | GB300×256 | MXFP8 | 8,832 | 1,306 |
| Nemotron 3 Ultra | GB300×256 | NVFP4 | 3,744 | 1,348 |
(README, MoE는 강제 균형 라우팅·드롭 없음)

## 기법
### 1. TP 역전파 통신·GEMM 순서 (`LinearWithGradAccumulationAndAsyncCommunication.backward`)
SP면 입력 all-gather를 async로 먼저 → dgrad GEMM → wait → dgrad reduce-scatter async → wgrad GEMM. `CUDA_DEVICE_MAX_CONNECTIONS=1` 로 하드웨어 큐를 1개로 만들어 "먼저 발행한 통신이 먼저 시작" 보장.
### 2. wgrad를 main_grad에 직접 누적
`fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(total_input, grad_output, weight.main_grad)` — 마이크로배치 누적에서 grad 텐서 할당·덧셈 제거.
### 3. 버킷 기울기 통신 (`param_and_grad_buffer.py`)
연속 버퍼 + 버킷, 마지막 파라미터 기울기가 준비되면 `_coalescing_manager` 로 묶어 async 발행. 시작 64원소 정렬, 끝 `lcm(DP,128[,2^16])` 패딩.
### 4. 분산 옵티마이저
기울기 reduce-scatter → 샤드 갱신(FP32 마스터) → 파라미터 all-gather를 다음 정방향과 겹침(`overlap_param_gather`).
### 5. 파이프라인
워밍업 마이크로배치 = PP−rank−1(인터리브는 ×2 + (청크−1)×그룹). 보낸 출력은 `out.data = torch.empty((1,))` 로 의사 해제하고 `Variable._execution_engine.run_backward` 직접 호출.
### 6. 어휘 병렬 CE
TP 랭크가 어휘 구간만 갖고 최대·합·정답 로짓만 all-reduce.
### 7. MoE 디스패처
permute(퓨즈드) → all-to-all/DeepEP → 전문가 → unpermute, 공유 전문가 계산과 통신 겹침.
### 8. 선택적 재계산 + RNG 추적기
`CudaRNGStatesTracker` 로 TP 랭크별 dropout 재현.

## 검증·측정
unit_tests + functional_tests(골든 손실 곡선), Bridge 성능 요약에 재현 레시피.

## 반면교사
환경변수(`CUDA_DEVICE_MAX_CONNECTIONS`) 의존 겹침 — 설정이 빠지면 조용히 겹침이 깨진다.

## 학습에 쓰는 법
단일 노드 RL/중형 모델: 데이터 병렬 + 버킷 겹침 + 분산 옵티마이저면 충분. 층 폭이 크면 TP+SP(노드 내), 깊으면 인터리브 PP.

## 출처
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/tensor_parallel/layers.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/distributed/param_and_grad_buffer.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/optimizer/param_layout.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/optimizer/distrib_optimizer.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/pipeline_parallel/schedules.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/ops/loss/cross_entropy.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/transformer/moe/token_dispatcher.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/tensor_parallel/random.py
- https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/README.md
