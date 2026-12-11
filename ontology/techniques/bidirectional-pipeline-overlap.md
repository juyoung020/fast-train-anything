# 양 끝에서 마이크로배치를 흘려 보내 한 랭크가 정방향 청크와 역방향 청크를 동시에 실행(overlapped_forward_backward)해 계산·통신 겹침 (`bidirectional-pipeline-overlap`)

- 분류: `parallelism-model`
- 병목: `communication`, `load-imbalance`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/DualPipe](../../analyses/deepseek-ai__DualPipe.md)

- 근거: [dualpipe/dualpipev.py · DualPipeV.step (Step 1~8), _forward_backward_compute_chunk](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/dualpipev.py)
- 효과: claim: 버블 1F1B (PP-1)(F+B) → DualPipe (PP/2-1)(F&B+B-3W), 파라미터 2배, 활성 PP+1; source: README.md; conditions: 같은 PP 단계 수
- 학습에 쓰는 법: MoE처럼 all-to-all 통신이 큰 모델에서 한 청크의 통신을 다른 청크의 계산 뒤에 숨긴다.
- 함정: 실제 겹침 이득은 모듈별 overlapped_forward_backward 를 직접 구현해야 생긴다(README 주의).
- 함정: DualPipe는 파라미터 2배 — DualPipeV는 장치 수를 PP/2로 줄여 해결.

```
# Step 1: nF0
step_1 = (num_ranks - rank - 1) * 2
# Step 2: nF0F1
step_2 = rank + 1
# Step 3: nB1W1F1 (Use zero bubble)
# Step 4 (Main step): nF0B1F1B0
step_4 = num_chunks - num_ranks * 2 + rank + 1
```

