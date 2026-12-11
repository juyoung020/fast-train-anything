# 여러 집합 통신을 ncclGroupStart/End 로 묶어 한 번에 실행(호출 오버헤드 상각) (`group-aggregated-collectives`)

- 분류: `launch-sync`
- 병목: `latency-bound`, `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/nccl-tests](../../analyses/NVIDIA__nccl-tests.md)

- 근거: [src/common.cu · agg_iters 루프](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/src/common.cu)
- 학습에 쓰는 법: 작은 텐서 여러 개를 동기화할 때 그룹으로 묶어 커널 실행·동기화 횟수를 줄인다

