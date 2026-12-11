# 같은 Warp 커널을 CUDA Graph 경로와 역방향 AD(BPTT) 경로가 공용, 버퍼는 인자로 (`shared-kernels-capture-and-ad`)

- 분류: `differentiation`
- 병목: `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- 근거: [docs/design/execution.md · ### Capture and automatic differentiation share one prerequisite](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/design/execution.md)
- 학습에 쓰는 법: 미분 가능 시뮬로 이득 튜닝·정책 학습을 하면서 같은 커널로 빠른 롤아웃도 하려면 호스트 경계를 없애는 작업 하나로 둘 다 연다
- 함정: 메모리 모델이 다름(캡처=지속 이중버퍼, BPTT=스텝마다 상태 1개) → 부품이 버퍼를 소유하지 말고 인자로 받아야 한다

