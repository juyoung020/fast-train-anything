# karpathy/nanoGPT — 최소 GPT 학습 루프

## 개요
train.py ~300줄, model.py ~300줄. 단일 GPU 학습 고속화 체크리스트의 원형.

## 속도 주장
| 주장 | 출처 |
|---|---|
| torch.compile로 ~250 → 135 ms/iter | README.md |

## 기법
1. `torch.compile(model)`.
2. bf16 autocast(fp16만 GradScaler), TF32 허용.
3. `F.scaled_dot_product_attention(is_causal=True)` 플래시 어텐션.
4. fused AdamW.
5. **데이터**: prepare.py가 uint16 .bin 생성 → `get_batch` 가 memmap 랜덤 슬라이스 + `pin_memory().to(non_blocking=True)`, 정방향 발행 직후 다음 배치 프리페치(GPU 유휴 제거, 워커 프로세스 불필요).
6. DDP 누적 중 `require_backward_grad_sync` 끔.
7. `zero_grad(set_to_none=True)`, `estimate_mfu`.

## 학습에 쓰는 법
RL·소형 모델 학습의 기본 설정 템플릿. 특히 "전처리는 미리, 학습 중엔 슬라이스+비동기 복사".

## 출처
- https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py
- https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py
- https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/README.md
