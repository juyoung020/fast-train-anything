# 상태 없는 마이크로커널이 출력의 일부 타일(m_idx, n_idx) 만 처리 — 스레드 분배·스케줄은 호출 런타임에 맡김 (`stateless-tile-ukernel-api`)

- 분류: `cpu-parallel`
- 병목: `developer-time`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [ARM-software/kleidiai](../../analyses/ARM-software__kleidiai.md)

- 근거: [README.md · flexibility to dispatch the operation among different working threads](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/README.md)
- 학습에 쓰는 법: 프레임워크의 기존 스레드 풀에 그대로 얹어 라이브러리 내부 풀과의 중첩(과다구독) 회피
- 함정: 호출자가 mr/nr 배수로 경계를 맞춰야 함(KAI_ASSERT)

```
The API of the micro-kernel is intended to provide the flexibility to dispatch the operation
among different working threads or process only a section of the output tensor.
```

