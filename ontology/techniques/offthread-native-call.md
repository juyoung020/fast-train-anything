# Rust 호출 중 GIL 해제(py.detach) + 파이썬 ThreadPoolExecutor(num_threads=8) 배치 인코딩 (`offthread-native-call`)

- 분류: `cpu-parallel`
- 병목: `preprocessing-cost`, `python-overhead`, `tail-latency`
- 사용 저장소: 2개

다른 이름: Rust 호출 중 GIL 해제(py.detach) + 파이썬 ThreadPoolExecutor(num_threads=8) 배치 인코딩, rayon 은 이득 없어 제거 / 긴 네이티브 시뮬 호출을 libuv 작업 스레드로(이벤트 루프 비차단)

## 사례

### [openai/tiktoken](../../analyses/openai__tiktoken.md)

- 근거: [src/py.rs · py.detach](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/src/py.rs), [tiktoken/core.py · encode_batch](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/tiktoken/core.py)
- 학습에 쓰는 법: 토큰화 데이터 로더를 프로세스 대신 스레드로 병렬화.

### [radarsimx/radarsimapp](../../analyses/radarsimx__radarsimapp.md)

- 근거: [bridge.ts · callAsync](https://github.com/radarsimx/radarsimapp/blob/58b5cc357e8d0af581f96123752c86e0c2ad299f/bridge.ts)
- 학습에 쓰는 법: 학습 UI·뷰어에서 시뮬 호출을 별도 스레드로 보내 대시보드가 멈추지 않게 한다.
- 함정: 인자 버퍼는 콜백까지 건드리면 안 됨, 두 호출이 교차 실행될 수 있음(주석)

```
function callAsync<T>(fn: NativeFunction, ...args: unknown[]): Promise<T> {
  fn.async(...args, (err, result) => ...)
```

