# 녹화한 그래프의 커널 노드 인자 중 바뀐 포인터만 비교해 노드 파라미터를 갱신하고 재생(재캡처 없음) (`cuda-graph-node-param-patch`)

- 분류: `launch-sync`
- 병목: `launch-overhead`, `python-overhead`, `recompilation`
- 사용 저장소: 1개

## 사례

### [turboderp-org/exllamav3](../../analyses/turboderp-org__exllamav3.md)

- 근거: [exllamav3/exllamav3_ext/graph.cu · Graph::record_param, Graph::launch](https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/graph.cu)
- 학습에 쓰는 법: 버퍼 주소만 바뀌는 스텝 루프(이중 버퍼 등)는 그래프를 다시 녹화하지 말고 노드 인자만 패치
- 함정: ROCm 은 그래프 재생 이득이 잡음 수준이고 인스턴스마다 2 MB 인자 풀이 갱신마다 커져서 기본 끔(주석)
- 함정: 캡처 전에 cuBLAS 핸들을 만들어 두어야 함 — 스레드 로컬 캡처 중 할당 금지

```
void* p_old_value = kernel_params[param_offset];
if (memcmp(p_old_value, &new_value, param_size)) {
    memcpy(p_old_value, &new_value, param_size);
    node_needs_update[node_idx] = true;
}
```

