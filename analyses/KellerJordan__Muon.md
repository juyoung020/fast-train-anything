# KellerJordan/Muon

## 개요
Muon(MomentUm Orthogonalized by Newton-schulz)의 기준 구현. 파일 하나(muon.py, 약 280줄). SGD-모멘텀(Nesterov) 업데이트를 만든 뒤, 2D 은닉 가중치마다 그 업데이트를 "가장 가까운 직교행렬"로 바꾼다. 직교화는 SVD 대신 Newton-Schulz 5차 다항 반복 5회를 bf16 으로 돌려 GPU 텐서코어에서 싸게 처리한다. 임베딩·출력 헤드·게인·바이어스는 내부 AdamW 로 처리(MuonWithAuxAdam).

## 속도 주장
| 주장 | 조건 | 출처 |
|---|---|---|
| CIFAR-10 94% 3.3 → 2.6 A100초 | airbench 레시피 | README.md |
| GPT-2 small 스피드런 1.35배 | modded-nanogpt | README.md |
| GPT-2 XL 성능을 $175 컴퓨트로 | 외부 트윗 | README.md |

## 기법
### 1. Newton-Schulz 5차 직교화 (newton-schulz-orthogonalized-update)
- 병목: 직교화를 SVD 로 하면 GPU 에서 느리고 fp32 필요. NS 반복은 matmul 만 써서 bf16 텐서코어로 돈다.
- 위치: `zeropower_via_newtonschulz5`
```python
a, b, c = (3.4445, -4.7750,  2.0315)
X = G.bfloat16()
if G.size(-2) > G.size(-1): X = X.mT          # 작은 쪽 Gram 행렬을 만들도록 전치
X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)   # 스펙트럴 노름 ≤ 1
for _ in range(steps):
    A = X @ X.mT
    B = b * A + c * A @ A                       # 5차 다항을 matmul 3개로
    X = a * X + B @ X
```
- 요령: 계수 (3.4445, −4.7750, 2.0315)는 0 근처 기울기를 최대화 — 수렴을 포기하는 대신 5회만에 특이값을 [0.5, 1.5] 근처로 몰아넣는다(docstring). 모델 성능엔 영향 없다고 주장.
- 레지스터·메모리 관점: X@X^T 를 짧은 변 기준으로 만들기 위한 전치가 곧 FLOP 절감. 반복당 GEMM 3개(m×n·n×m, m×m·m×m, m×m·m×n).
- 함정: 정규화 없이 돌리면 bf16 에서 발산. 정확한 직교가 필요하면(예: 회전 행렬) 쓰지 말 것.
- 학습에 쓰는 법: 은닉층이 큰 MLP/트랜스포머 정책망에서 Adam 대비 스텝 수 절감.

### 2. 파라미터 그룹별 하이브리드 옵티마이저 (hybrid-optimizer-param-groups)
- MuonWithAuxAdam 이 `use_muon` 플래그로 그룹마다 규칙 분기. 예시 lr: 헤드 0.22, 임베딩 0.6, 스칼라 0.04(Adam), 은닉 0.05(Muon).
- 함정: 첫 conv·임베딩·헤드는 Muon 금지(README).

### 3. 라운드로빈 분산 계산 + all_gather (round-robin-param-compute-allgather)
```python
params = sorted(params, key=lambda x: x.size(), reverse=True)
for base_i in range(len(params))[::ws]:
    if base_i + rank < len(params): ...   # 내 몫 행렬만 NS 계산
    dist.all_gather(params_pad[base_i:base_i+ws], params_pad[base_i+rank])
```
- 크기 내림차순 정렬로 같은 라운드 텐서 크기를 비슷하게, 빈 칸은 empty_like 로 패딩.
- grad None → zeros 로 채워 집단통신 순서를 유지(주석 처리된 `continue` 흔적).

### 4. 형상 기반 업데이트 크기 보정 (update-rms-shape-scaling)
`update *= max(1, rows/cols)**0.5` — 폭을 바꿔도 lr 을 재튜닝하지 않도록 하는 muP 식 보정. lr 단위는 "업데이트당 스펙트럴 노름".

## 검증·측정
테스트 없음. 효과는 외부 스피드런 기록(modded-nanogpt records, cifar10-airbench)로 검증.

## 반면교사
- grad None 을 건너뛰면 분산 교착 — 반드시 0 기울기로 참여.

## 출처
- https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py
- https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/README.md
- https://kellerjordan.github.io/posts/muon/
