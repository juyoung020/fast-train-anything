# 현재 메시 정점 수 / 코어당 정점 수로 계산 노드 수를 자동 요청 (`problem-size-resource-request`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/pyrefine](../../analyses/nasa__pyrefine.md)

- 근거: [pyrefine/adaptation_driver.py · AdaptationDriver._set_node_request_size](https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/adaptation_driver.py)
- 학습에 쓰는 법: 문제 크기가 커지는 커리큘럼에서 병렬 자원(환경 수·GPU 수)을 크기에 비례해 자동 산정.

```
cores_request = vertex_count / component.vertices_per_cpu_core
request = int(np.ceil(cores_request / component.pbs.ncpus_per_node))
```

