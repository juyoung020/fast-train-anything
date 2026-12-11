# 통신 프로세스를 NIC 가 붙은 NUMA 노드에 고정하고 NIC 인터럽트도 같은 노드로 (`numa-irq-pinning`)

- 분류: `cpu-parallel`
- 병목: `cache-miss`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [pytorch/gloo](../../analyses/pytorch__gloo.md)

- 근거: [docs/latency.md · NUMA locality](https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/docs/latency.md)
- 효과: claim: TSO 없이 10Gb/s CPU 100% vs TSO 로 40Gb/s(선로 속도) CPU 30% (일화); source: docs/latency.md; conditions: 고대역 NIC TCP
- 학습에 쓰는 법: 데이터 로더·액터 프로세스를 GPU·NIC 와 같은 NUMA 노드에 고정
- 함정: numactl 만으로는 부족, /proc/irq/*/smp_affinity 로 인터럽트도 고정해야 함

