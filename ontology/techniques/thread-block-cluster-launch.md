# Hopper 스레드 블록 클러스터(__cluster_dims__) 지정, 블록 수가 클러스터 배수인지 검사 (`thread-block-cluster-launch`)

- 분류: `kernel-structure`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- 근거: [warp/_src/context.py · _validate_cluster_launch](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py)
- 학습에 쓰는 법: 분산 공유메모리가 필요한 큰 타일 작업에서
- 함정: CC<9.0 에선 조용히 무시

