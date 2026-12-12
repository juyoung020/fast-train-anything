# Async TP — all-gather+matmul 을 피어별 조각 matmul 로 쪼개고 전송은 SymmetricMemory + cudaMemcpyAsync (`copy-engine-collective-matmul-decompose`)

- 분류: `communication-overlap`
- 병목: `communication`, `gpu-idle`
- 사용 저장소: 1개

다른 이름: Async TP — all-gather+matmul 을 피어별 조각 matmul 로 쪼개고 전송은 SymmetricMemory + cudaMemcpyAsync(복사 엔진, SM 0개), 두 스트림 교대로 웨이브 양자화 손실 상쇄

## 사례

### [ref/meta](../../analyses/ref__meta-llama3-llama4-pytorch-blogs.md)

- 근거: [https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487 · Async TP](https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487)
- 효과: claim: Llama3 8B 정방향 ~29%, 70B ~20%, 종단 ~8%; source: https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487; conditions: 64 H100, NVSwitch, 노드 안
- 학습에 쓰는 법: TP 통신을 SM 을 뺏지 않고 숨김.
- 함정: 큰 matmul 에서만 이득, 노드 내 한정

