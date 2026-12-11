# apple-aiml-research/ml-cross-entropy — Cut Cross-Entropy

## 개요
LM 손실의 로짓 행렬 [N,V] 를 전역 메모리에 만들지 않는 Triton 커널. 순전파 = indexed_dot(정답 로짓) + lse_forward(타일 matmul + 온라인 logsumexp). 역전파 = 타일별 로짓 재계산 → softmax 기울기 → dE·dC.

## 주장
Gemma 2 2B: 손실 메모리 24GB → 1MB, 분류기 헤드 학습 메모리 28GB → 1GB, 속도·수렴 손해 없음(README).

## 기법
- **softmax-sparsity-grad-filter**: 블록 |softmax - onehot| 가 모두 filter_eps 미만이면 return(두 기울기 모두 필터 시) — 확률 대부분이 0 에 가까운 성질 이용.
- **vocab-reorder-by-avg-logit**: 순전파에서 평균 로짓을 저장, 역전파 전에 argsort 로 어휘 순서를 정해 무시 가능 원소가 같은 블록에 모이게.
- **spinlock-blocked-accumulate**: dE 를 여러 어휘 블록 프로그램이 같은 행에 누적 → D 구간별 n_locks 스핀락(atomic_cas/atomic_xchg) + evict_last 로드/스토어, 선택적 Kahan 2Sum.
- 변형: cce(기본) / torch_compile(빠르나 메모리 큼) / cce_kahan / cce_kahan_full_c(사전학습용) / cce_exact(기준).
- GROUP_B 타일 그룹핑으로 L2 재사용(일반 Triton matmul 관례).

## 검증
torch 참조 대조 테스트(손실·역전파·lse·z-loss·vocab parallel·FSDP2).

## 출처
- https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/README.md
- https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/cce_backward.py
- https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/cce.py
- https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/cce_lse_forward.py
- https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/indexed_dot.py
