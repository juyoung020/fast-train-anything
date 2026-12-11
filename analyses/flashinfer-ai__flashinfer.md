# flashinfer-ai/flashinfer 분석

## 개요
vLLM·SGLang 이 쓰는 서빙 커널 라이브러리(어텐션·샘플링·GEMM·MoE). 학습과 직접 관련은 일부지만 "CPU plan / GPU run 분리", "그래프 호환 가변 크기", "정렬 없는 샘플링" 은 RL 롤아웃에 그대로 쓸 수 있다. 읽은 커밋 `a27e4bd`.

## 속도 주장
README 에 정량 수치 없음(블로그 링크).

## 기법
1. **plan/run 분리** (`attention/scheduler.cuh`) — 배치 길이로 CPU 에서 작업 분할을 계산해 pinned 버퍼에 쓰고 `cudaMemcpyAsync`. run 커널은 계획만 읽는다.
2. **KV 청크 이분 탐색** — 분할 후 작업 수 ≤ 상한인 최소 청크 크기.
   ```cpp
   while (low < high) { mid=(low+high)/2; new_batch_size = Σ ceil(qo/qchunk)*ceil(kv/mid);
     if (new_batch_size > max_batch_size_if_split) low = mid+1; else high = mid; }
   ```
3. **CUDA Graph 호환** — 더미 최대 크기로 타일·버퍼 상한 고정, 그래프 모드에선 split_kv 항상 켬, plan 만 재실행.
4. **페이지 KV** (`page.cuh`) — indptr/indices/last_page_len.
5. **permuted smem** (`permuted_smem.cuh`) — `i*stride + (j ^ (i%8))`.
6. **정렬 없는 샘플링** (`sampling.cuh`) — 역CDF 샘플 → 피벗 두 개로 이분 → 거부 재시도. 피벗은 FTZ 없는 IEEE 연산(#769/#774), 결정적 블록 스캔 선택 가능.
7. **JIT + 사전 빌드 캐시** — 아키텍처별 jit-cache 휠, 버전 불일치 시 JIT 폴백.

## 검증·측정
`tests/` 의 PyTorch 참조 대조, `benchmarks/` 스윕.

## 반면교사
- `probs *= inv_temp` 는 저온에서 확률이 1 을 넘음(PR #5088).
- FTZ 피벗 계산이 무한 루프/비결정 유발 이력.

## 학습에 쓰는 법
RL 롤아웃의 행동 샘플링을 GPU 정렬 없이, 가변 길이 배치 계획은 스텝당 CPU 1회 + 비동기 복사, 그래프는 최대 크기 고정.

## 출처
- https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/attention/scheduler.cuh
- https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/permuted_smem.cuh
- https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/sampling.cuh
- https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/page.cuh
- https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/README.md
