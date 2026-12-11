# srush/Triton-Puzzles — Triton 퍼즐 12개(인터프리터로 GPU 없이)

## 개요
GPU-Puzzles의 Triton판. 순서는 상수 더하기 → 외적 → 융합 외적 → 융합 역전파 → Long Sum → Long Softmax → Simple FlashAttention → 2D Conv → Matmul → 양자화 Matmul이다. Triton 인터프리터 모드(Triton-Viz)로 CPU에서 돌리며, 블록 적재/저장 마스크와 포인터 산술을 그림으로 보여 준다.

## 속도 주장
없음.

## 기법
### 1. 블록 온라인 softmax / FlashAttention (online-softmax-flash-tiling)
Long Softmax 퍼즐은 행을 블록으로 나눠 max와 합을 한 번의 읽기로 갱신한다(지수 재스케일). Simple FlashAttention 퍼즐은 이 요령을 QK^T·V에 그대로 쓴다.

### 2. 적재 직후 역양자화 matmul (fused-dequant-mma-gemm)
양자화 Matmul 퍼즐은 4비트 묶음 가중치와 scale·shift를 블록으로 적재하고, 블록 안에서 풀어 바로 `tl.dot` 에 넣는다. 역양자화한 가중치를 HBM에 다시 쓰지 않는다.

## 검증·측정
퍼즐마다 참조 함수와 비교한다(인터프리터).

## 학습 고속화 적용
- Triton 커널의 마스크·경계 버그는 인터프리터로 CPU에서 먼저 잡는다(GPU 공유 환경에서 유용).

근거: https://github.com/srush/Triton-Puzzles/blob/4d794abed02292081500ebf4b1e35cd5fc5fb019/Triton-Puzzles.ipynb
