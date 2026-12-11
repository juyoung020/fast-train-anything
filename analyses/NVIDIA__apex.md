# NVIDIA/apex 분석

## 개요
혼합 정밀·분산 학습 확장. 지금은 다수 기능이 PyTorch 로 흡수됐지만 multi_tensor_apply·융합 옵티마이저·그래프 캡처 옵티마이저의 원형 코드로 가치가 있다. 읽은 커밋 `dd26d1c`.

## 기법
1. **multi_tensor_apply** (`csrc/multi_tensor_apply.cuh`) — 주소·크기·`block_to_tensor`·`block_to_chunk` 표를 커널 인자 구조체로. depth 별 최대 텐서 수 {110,64,48,36,30,24}, 블록 320. 표가 차면 launch 후 걸친 텐서를 다음 배치 0번으로.
2. **융합 Adam** (`csrc/multi_tensor_adam.cu`) — ILP 4 레지스터 배열, 원소당 한 번 로드/스토어.
3. **캡처 가능 옵티마이저** — `AdamCapturableFunctor` 가 `*step`, `*lr`, `*inv_scale` 를 장치에서 읽음. `FusedAdam(capturable=True)` 는 lr 을 GPU 텐서로.
4. **noop_flag** — 오버플로 시 장치 플래그로 건너뜀, 호스트 동기 없음.
5. **융합 LayerNorm** — 은닉 크기별 커널 특성 템플릿.

## 검증
`tests/` 단위 테스트(참조 대조).

## 학습에 쓰는 법
학습 스텝 전체를 CUDA Graph 로 묶을 때 옵티마이저 스칼라를 장치 텐서로 두는 요령, 텐서 수백 개를 한 launch 로 묶는 표 구조.

## 출처
- https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/csrc/multi_tensor_apply.cuh
- https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/csrc/multi_tensor_adam.cu
- https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/apex/optimizers/fused_adam.py
- https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/apex/contrib/csrc/layer_norm/ln_fwd_kernels.cuh
