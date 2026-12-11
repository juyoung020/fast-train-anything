# gpu-mode/lectures — GPU MODE 강의 보조 코드

## 개요
CUDA MODE/GPU MODE 주간 강의(1~125회)의 코드·슬라이드. 코드 자체는 짧은 교육용이지만, 강의 8(CUDA 성능 점검표)·9(축약)·12(Flash Attention)·18(융합 커널)이 핵심. 강의 목록 자체가 커널 최적화의 커리큘럼(CUTLASS·CuTe·Triton internals·SASS·TorchTitan·FlashInfer·메가커널).

## 기법
- **layered-profiling**: 강의 1 — torch 프로파일러, nsys, ncu, load_inline.
- **coalesced-thread-mapping / shared-memory-stencil-cache / thread-coarsening**: 강의 8 점검표(coalesce, occupancy, coarsening, privatization, divergence, tiling .cu).
- **reduction-order-nondeterminism**: 강의 9 — `[1e-20]*10 + [1e20,-1e20]` 순서 바꾸면 0 vs 1e-19, fp16에서 1000+0.001=1000. atomicAdd 축약은 비결정적.
- **online-softmax-flash-tiling**: 강의 12 — d=128, B_r=8, B_c=32, 출력 누산기 레지스터, 레지스터 스필 비교판.
- **elementwise-chain-fusion**: 강의 18 — torch.compile 생성 Triton을 읽고 수동 융합 커널 작성. Horace He "brrr" 참조.

## 반면교사
교육용 축약 커널은 float atomicAdd로 끝나 비결정적. 재현성 필요하면 2단 축약.

## 학습에 쓰는 법
최적화 착수 순서: 프로파일(강의 1) → 점검표(강의 8) → 축약 결정성 정책(강의 9) → 융합(강의 18).

## 출처
- https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_008/coarsening.cu
- https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_009/reduce_coarsening.cu
- https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_009/nondeterminism.py
- https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_009/accuracy.py
- https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_012/flash_attention.cu
- https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_018/README.md
- https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/README.md
