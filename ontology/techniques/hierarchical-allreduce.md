# 노드 내 감산(NVLink/공유메모리) → 노드 간 all-reduce → 노드 내 브로드캐스트의 계층 all-reduce (`hierarchical-allreduce`)

- 분류: `multi-device`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [horovod/horovod](../../analyses/horovod__horovod.md)

- 근거: [horovod/common/parameter_manager.cc · hierarchical_allreduce 튜닝 항목](https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/parameter_manager.cc)
- 학습에 쓰는 법: 노드 내 대역폭이 노드 간보다 훨씬 클 때 노드 간 전송 바이트를 줄인다

