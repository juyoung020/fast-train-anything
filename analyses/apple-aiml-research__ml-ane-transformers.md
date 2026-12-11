# apple-aiml-research/ml-ane-transformers 분석

## 개요
ANE 배포용 트랜스포머 참조 구현과 HF distilbert 최적화판. 커밋 `590eb35`.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 최대 10배 빠름, 피크 메모리 14배 감소 | README.md | iPhone 13 iOS16, distilbert seq128 |

## 기법
1. **(B,C,1,S) 배치 + 1x1 Conv2d** (`reference/layer_norm.py`, `multihead_attention.py`). LayerNorm은 채널 축 평균을 직접 계산.
2. **헤드별 쪼개기** — `q.split` 후 헤드마다 einsum. K는 한 번만 전치.
3. **동치 파라미터 재매핑 훅** — LayerNorm scale/bias 순서 차이를 `bias/weight`로 보정해 원래 체크포인트 그대로 로드.

## 검증·측정
원본 대비 출력 PSNR. 시간은 rough_timeit(워밍업 없음) — 실제 비교는 Xcode 성능 리포트.

## 출처
- https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/reference/multihead_attention.py
- https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/reference/layer_norm.py
- https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/huggingface/distilbert.py
- https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/testing_utils.py
- https://machinelearning.apple.com/research/apple-neural-engine
