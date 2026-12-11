# deepseek-ai/EPLB — 전문가 병렬 부하 분산기

## 개요
DeepSeek-V3/R1 서비스에 실제 배포된 MoE 전문가 배치 알고리즘. 전문가별 부하 추정치(층 × 전문가)를 받아 ① 무거운 전문가를 복제하고 ② 복제본을 GPU에 균형 있게 배치한 표(phy2log, log2phy, logcnt)를 돌려준다. 코드 1개 파일(eplb.py). 부하 예측 방법(예: 과거 통계 이동평균)은 범위 밖.

## 속도 주장
저장소 자체 수치 없음. 운영 수치는 DeepInfer QA 문서: 프리필 moe_lb(가장 느린 랭크/평균) 1.074(EP4DP4)·1.045(EP2DP2), 디코드 1.090.

## 기법

### 1. 복제(redundant-expert-replication)
- 병목: 핫 전문가가 있는 GPU가 스텝 전체를 붙잡는다(straggler).
- 구현: `replicate_experts` — 남은 슬롯마다 `weight / logcnt` 가 가장 큰 논리 전문가를 하나 더 복제. 이는 "복제본 하나당 부하"의 최댓값을 줄이는 탐욕법.
```python
for i in range(num_log, num_phy):
    redundant_indices = (weight / logcnt).max(dim=-1).indices
    phy2log[:, i] = redundant_indices
    logcnt[arangen, redundant_indices] += 1
```
- 효과: 최대 부하/평균 부하 비를 1에 가깝게.
- 함정: 복제본은 가중치 메모리를 쓴다. 통계가 낡으면 효과 없음.

### 2. 개수 고정 탐욕 포장(greedy-balanced-bin-packing)
- `balanced_packing`: 무게 내림차순으로, 자리 남은 팩 중 가장 가벼운 곳에 넣는다(LPT 규칙, 팩당 개수 고정).
- 계층 정책(`rebalance_experts_hierarchical`): Step 1 그룹을 노드에 포장 → Step 2 노드 안에서 복제 → Step 3 복제본을 GPU에 포장. group-limited routing(토큰이 고르는 그룹 수 제한)과 맞물려 같은 그룹을 같은 노드에 두면 노드 간 트래픽이 준다.
- 전역 정책: `num_groups % num_nodes != 0` 이면 그룹·노드 1개로 보고 같은 함수 호출(디코드 큰 EP용).
- 반환 `log2phy` 는 scatter 한 번으로 만든 역표(-1 패딩).

## 학습에 쓰는 법
- MoE 학습에서 N 스텝 통계로 M 스텝마다 재배치(DeepInfer는 100/1,000, 1,000/10,000).
- 일반화: 작업량이 다른 조각을 장치에 나눌 때 "복제 + LPT 포장 + 계층(느린 링크 먼저)" 3단계.

## 검증·측정
테스트 없음. README 예제 출력으로 확인.

## 반면교사
- 파이썬 루프(층 × 그룹) — 재배치가 드물어서 허용되는 설계. 매 스텝 돌리면 안 된다(매 배치용은 LPLB).

## 출처
- https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py
- https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/README.md
- https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md
