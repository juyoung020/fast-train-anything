# MoonshotAI/Moonlight

## 개요
"Muon is Scalable for LLM Training" 보고서(Moonlight.pdf)와 예제 코드(examples/toy_train.py). Muon 을 3B 활성/16B MoE·5.7T 토큰까지 키울 때 필요한 두 가지 — (1) weight decay 추가, (2) 행렬 형상별 업데이트 RMS 를 AdamW 와 맞추는 보정 — 를 제시. 분산 구현은 Megatron-LM PR 1428.

## 속도 주장
| 주장 | 조건 | 출처 |
|---|---|---|
| AdamW 대비 학습 FLOPs 약 52% (약 2배 효율) | 스케일링 법칙, compute-optimal | README.md |

## 기법
### 1. 업데이트 RMS 맞춤 (update-rms-shape-scaling)
```python
A, B = param_shape[:2]
adjusted_ratio = 0.2 * math.sqrt(max(A, B))   # 직교행렬 RMS=1/sqrt(max) → 0.2 로
adjusted_lr = lr * adjusted_ratio
```
- 효과: AdamW 업데이트 RMS(경험상 0.2~0.4)와 맞춰 AdamW 의 lr·wd 를 재사용. 행렬·비행렬 파라미터가 한 lr 을 공유.
- 함정: KellerJordan 판 보정(max(1,A/B)^0.5)과 lr 단위가 다르다. 섞어 쓰지 말 것.

### 2. Decoupled weight decay (decoupled-weight-decay-matrix-optimizer)
`p.mul_(1 - lr*wd)` 를 업데이트 전에. 보고서: 장기 학습에서 가중치 RMS 증가를 막아 확장성의 핵심.

### 3. 하이브리드 그룹 / NS5 + torch.compile
ndim·이름(embed_tokens, lm_head)으로 Muon/AdamW 분리. NS 함수에 @torch.compile.

## 검증·측정
코드 테스트 없음. 보고서의 스케일링 법칙 곡선과 MMLU 등 벤치 표.

## 반면교사
- toy 예제는 `loss.item()` 을 매 스텝 로그 — 호스트 동기화(no-host-sync 위반). 예제이므로 실사용 시 제거.

## 출처
- https://github.com/MoonshotAI/Moonlight/blob/c2ad5b20c605086526a179d36901bfc41b52b44b/examples/toy_train.py
- https://github.com/MoonshotAI/Moonlight/blob/c2ad5b20c605086526a179d36901bfc41b52b44b/README.md
- https://github.com/NVIDIA/Megatron-LM/pull/1428
