# 값 축·2의 거듭제곱 축·타입 축(템플릿 인스턴스)의 데카르트 곱을 자동 벤치하고 처리량(GB/s·elem/s) 함께 보고 (`parameter-axis-sweep`)

- 분류: `autotuning`
- 병목: `developer-time`
- 사용 저장소: 1개

## 사례

### [NVIDIA/nvbench](../../analyses/NVIDIA__nvbench.md)

- 근거: [nvbench/benchmark_base.cuh · add_int64_axis, add_int64_power_of_two_axis, NVBENCH_TYPE_AXES](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/benchmark_base.cuh), [nvbench/state.cuh · add_global_memory_reads, add_element_count](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/state.cuh)
- 학습에 쓰는 법: 블록 크기·개체 수·정밀도(float/double) 축을 동시에 스윕해 크기별 최적 설정표를 만든다

