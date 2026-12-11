# 작업자별 실행 큐 + 빈 큐 작업자는 서로소 보폭의 무작위 순회로 다른 큐에서 훔침(소유자 PopFront 는 단일 스레드 최적화) (`work-stealing-coprime-walk`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`, `lock-contention`
- 사용 저장소: 1개

## 사례

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- 근거: [include/onnxruntime/core/platform/EigenNonBlockingThreadPool.h · ThreadPoolTempl::Steal / all_coprimes_](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/include/onnxruntime/core/platform/EigenNonBlockingThreadPool.h)
- 학습에 쓰는 법: 에피소드 길이가 제각각인 CPU 환경 롤아웃의 부하 불균형 해소

```
// Coprimes are used for random walks over all threads in Steal
```

