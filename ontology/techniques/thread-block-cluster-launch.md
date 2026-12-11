# 배치가 작아 SM 이 놀면 한 행을 클러스터(16 CTA)로 나눠 각자 top-k 후 CTA0 이 DSMEM 으로 모아 최종 선택 (`thread-block-cluster-launch`)

- 분류: `kernel-structure`
- 병목: `gpu-idle`, `low-occupancy`, `memory-bandwidth`
- 사용 저장소: 2개

다른 이름: Hopper 스레드 블록 클러스터(__cluster_dims__) 지정, 블록 수가 클러스터 배수인지 검사 / 배치가 작아 SM 이 놀면 한 행을 클러스터(16 CTA)로 나눠 각자 top-k 후 CTA0 이 DSMEM 으로 모아 최종 선택

## 사례

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- 근거: [warp/_src/context.py · _validate_cluster_launch](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py)
- 학습에 쓰는 법: 분산 공유메모리가 필요한 큰 타일 작업에서
- 함정: CC<9.0 에선 조용히 무시

### [deepseek-ai/DeepSelect](../../analyses/deepseek-ai__DeepSelect.md)

- 근거: [csrc/cuda_kernels/v3_cluster/topk_select.cuh · v3_cluster](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3_cluster/topk_select.cuh)
- 학습에 쓰는 법: 행 수 < SM 수인 리덕션은 행 하나를 여러 SM 에.

