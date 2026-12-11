# deepseek-ai/DeepSelect — DSA·샘플러용 TopK

## 개요
torch.topk 대비 2~20배(README, 유효 메모리 대역 기준). bf16 인덱서(topk=512 중심), fp32 샘플러(vocab ~128K).

## 알고리즘 (threshold-filter-radix-topk)
임계 T=−∞ 에서 시작, 블록(B)을 **무작위 순서**로 읽어 T 초과만 후보에 append, 후보 ≥ k+B2 면 공유메모리 radix select 로 k 개로 줄이고 T 갱신. 입력은 정확히 한 번 연속 블록으로 읽힘. 기대 추가 작업 E[W] ≤ (1+k/B2)(k+B+B2)·H_m, B,B2=Θ(k) 면 O(k log(N/k)). k=512 이면 B=B2=1024 권장.

## 레지스터·명령 수준 요령
- **비트마스크 한 번 스캔(bitmask-ffs-compaction)**: `set.gtu.s32.bf16x2`(bf16 2개 비교, 참이면 16비트 0xFFFF) → `prmt.b32 0x7531` 로 바이트 추출 → `dp4a.s32.s32` 가중 0xF8FCFEFF 로 4비트 니블 → `mad.lo.u32` 로 마스크에 누적. 그 후 `__ffs(mask)-1`, `mask &= mask-1` 로 적중만 `st.shared.v2.u32`. 카운트+쓰기 이중 스캔 제거.
- **정수 덧셈을 float 로(float-add-for-int-add)**: 0..2^22 정수의 비트를 비정규 float 로 보아 FADD — 비교·비트 연산과 정수 파이프 경합 회피(mad 는 FFMA 의 절반 처리량).
- `.gtu` 로 NaN 을 적중 처리해 `__syncthreads_or` 로 NaN 검출 → trap.
- 입력은 TMA(3~5단) + 스위즐 로드, 1024B 정렬 공유메모리.
- 작은 배치·웨이브 양자화: 클러스터 16 CTA 로 행 분할 후 CTA0 이 병합(thread-block-cluster-launch).
- 조합별 인스턴스 파일(maxtopk, 스레드, occupancy, B, B2, TMA 단계) + `__launch_bounds__(N, occ, 1)`.

## 함정
topk ≤ 4096, vocab < 2^23, 입력 행 stride 정렬 요구, 동점 인덱스 순서 보장 없음, sorted_index/return_value 비용.

## 출처
- https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/docs/DeepSelect-deep-dive.md
- https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh
- https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3/topk_select.cuh
