# mit-han-lab/omniserve (QServe + LServe)

## 개요
W4A8KV4 서빙(QServe)과 희소 어텐션 긴 문맥 서빙(LServe) 통합. 핵심: "INT4 서빙의 병목은 느린 CUDA 코어에서의 역양자화(20~90% 오버헤드)". 그래서 4비트 가중치를 INT8 로만 복원해 INT8 텐서코어를 쓰고, 복원도 레지스터 수준 병렬로.

## 속도 주장
| 모델 | A100 | L40S | 출처 |
|---|---|---|---|
| Llama-3-8B | 1.2배 | 1.4배 | README (vs TensorRT-LLM) |
| Qwen1.5-72B | 2.4배 | 3.5배 | 〃 |

## 기법
### 1. 2단계 양자화 + INT8 텐서코어
채널별 FP 스케일로 INT8 → 그룹별 INT8 스케일·영점으로 UINT4. 실행 시 UINT4→INT8 복원 후 `mma.sync.m16n8k32.s32.s8.s8.s32`, FP 스케일(wscales·ascales)은 에필로그 1회.

### 2. SWAR 역양자화 (`share_to_reg_one_stage_B`)
```cpp
uint32_t loaded_0 = loaded.x & 0x0F0F0F0F;          // 니블 4개
uint32_t ptr_0 = loaded_0 * scale_0;                // 4바이트 동시 곱
ptr[0] = __vadd4(ptr_0, __byte_perm(packed_zeros, 0, 0x00000000));
```
범위가 바이트 안에 머물도록 2단계 양자화가 보장해야 성립.

### 3. GEMM 골격
cp.async.cg + L2 캐시 힌트 다단 파이프라인, 공유메모리 패딩, `ldmatrix`, `get_block_idx_mapping` 로 log_tile 래스터 스위즐.

### 4. KV4 어텐션
SmoothAttention 으로 키 이상치 완화, 디코드 어텐션 커널에서 역양자화.

## 학습에 쓰는 법
저비트 배포 정책을 정수 텐서코어로 돌리려면 "복원 결과가 INT8 범위"가 되게 양자화 설계. 작은 정수 묶음은 SWAR 로.

## 반면교사
비트만 줄이고 역양자화를 CUDA 코어에 얹으면 큰 배치에서 오히려 느리다.

## 출처
- https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu
- https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/README.md
