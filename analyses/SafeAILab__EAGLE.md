# SafeAILab/EAGLE — 특징 수준 투기 디코딩

## 개요
EAGLE-1(특징 외삽 초안 헤드) → EAGLE-2(신뢰도 기반 동적 트리) → EAGLE-3(저·중·고층 특징 융합 + 학습 시 테스트 모사). 출력 분포는 일반 디코딩과 같다(무손실).

## 속도 주장
| 판 | 주장 | 조건 |
|---|---|---|
| EAGLE-1 | 일반 대비 3x, Lookahead 대비 2x, Medusa 대비 1.6x | Vicuna 13B, 2x RTX 3090 fp16 |
| EAGLE-2 | 일반 대비 4x | 13B |
| EAGLE-3 | 일반 대비 5.6x | 13B |

## 기법
1. **특징 수준 초안 헤드** (`cnets.py` Model): 목표 모델 lm_head·임베딩 공유, 디코더 1층.
2. **동적 트리** (`topK_genrate`): 깊이별 cu_scores = 자식 로그확률 + 부모 누적 → 상위 top_k 만 확장, 끝에 전체 상위 total_tokens(63) 선택, parents 로 트리 마스크 구성. 검증은 `tree_decoding` 한 번 + `evaluate_posterior`(cumprod 수락 길이).
3. **사전 할당 KV** (`kv_cache.py`): 수락 토큰만 copy_.

## 반면교사
- 트리 마스크를 .tolist() + 파이썬 루프로 생성(호스트 동기화).

## 학습에 쓰는 법
- 롤아웃 지연이 병목이고 배치가 작을 때. 배치가 크면 GPU 여유 계산이 줄어 이득 감소(측정 필요).

## 출처
- https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/README.md
- https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/cnets.py
- https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/utils.py
- https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/kv_cache.py
- https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/evaluation/speed.py
