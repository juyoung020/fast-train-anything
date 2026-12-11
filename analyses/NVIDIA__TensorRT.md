# NVIDIA/TensorRT — 공개 플러그인·trtexec

커밋 `249202464db09fcc17661af1c51a7f9c282e94cd`. 빌더 본체 비공개 → relevance partial.

## 기법
1. **잔차+편향+LayerNorm 단일 통과** (`fused-residual-layernorm-single-pass`) — `skipLayerNormKernel.cu::skipln_vec`: 스레드당 VPT 원소 벡터 복사, (합·제곱합) kvp 를 `cub::BlockReduce` 1회, `rsqrt(E[x²]-μ²+ε)`. 1/ld 를 먼저 곱해 fp16 범위 보호. int8 판은 half2 합산.
2. **3스트림 깊이 2 겹치기** (`copy-compute-stream-overlap`) — `sampleInference.cpp::IterationBase`: 입력·계산·출력 스트림, 이벤트로 의존 연결.
3. **스핀 대기 동기** (`spin-wait-event-sync`) — 기본 켜짐. CPU 코어 1개 점유 주의.
4. **CUDA Graph** (`cuda-graph-capture`) — 기본 켜짐, 그래프 중엔 층 타이밍 불가.
5. **측정 기본값** (`measure-warmup-batch-sync`) — 워밍업·지속시간·전송 제외·프로파일 실행 분리.
6. **타이밍 캐시** (`persistent-disk-result-cache`).
- 아키텍처(sm75~sm120)·시퀀스 길이(64~512)별로 사전 컴파일된 융합 MHA 커널을 고르는 구조(`plugin/bertQKVToContextPlugin/fused_multihead_attention/`)도 있음.

## 학습에 쓰는 법
CPU 시뮬→GPU 정책 구조에서 관측 H2D/계산/D2H 3스트림 겹치기. 측정은 전송 제외 커널 수치와 종단 간 수치를 분리.

## 반면교사
층별 프로파일링 켠 채 처리량 측정 금지.

## 출처
- https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/plugin/skipLayerNormPlugin/skipLayerNormKernel.cu
- https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleInference.cpp
- https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleOptions.cpp
