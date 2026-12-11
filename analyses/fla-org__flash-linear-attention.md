# fla-org/flash-linear-attention 분석

## 개요
선형 어텐션·게이트 델타 규칙 등 순환형 시퀀스 모델의 Triton 커널. 청크 병렬 알고리즘의 실전 구현. 읽은 커밋 `761f54e`.

## 기법
1. **청크 상태 커널** (`fla/ops/common/chunk_h.py::chunk_fwd_kernel_h`) — h[BK,BV] FP32 레지스터, 청크마다 `h *= exp2(g_last)`, `v *= exp2(g_last - g)`, `h += K^T V`(tl.dot). BS 간격으로만 h 저장.
2. **가변 길이** — `cu_seqlens` 로 bos/eos, 패딩 없음. `cu_seqlens_cpu` 를 넘기면 호스트 동기 회피.
3. **전처리 캐시** — `@tensor_cache` 로 청크 인덱스 재사용.
4. **재컴파일 방지** — `do_not_specialize=['T']`, 선택 기능은 `@triton.heuristics` constexpr.
5. **autotune key** 에서 T 제외.

## 검증
`tests/ops` 가 naive 순환 참조와 비교.

## 반면교사
- 부분 청크 감쇠 지수 오버플로로 NaN — `tl.where` 마스크.

## 학습에 쓰는 법
가변 길이 에피소드 학습: 패킹 + cu_seqlens, 길이 인자는 특수화 제외, 메타데이터는 스텝당 1회 캐시. 감쇠 순환은 청크 행렬곱으로.

## 출처
- https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/common/chunk_h.py
- https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/utils/index.py
