# 긴 네이티브 시뮬 호출을 libuv 작업 스레드로(이벤트 루프 비차단) (`offthread-native-call`)

- 분류: `cpu-parallel`
- 병목: `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [radarsimx/radarsimapp](../../analyses/radarsimx__radarsimapp.md)

- 근거: [bridge.ts · callAsync](https://github.com/radarsimx/radarsimapp/blob/58b5cc357e8d0af581f96123752c86e0c2ad299f/bridge.ts)
- 학습에 쓰는 법: 학습 UI·뷰어에서 시뮬 호출을 별도 스레드로 보내 대시보드가 멈추지 않게 한다.
- 함정: 인자 버퍼는 콜백까지 건드리면 안 됨, 두 호출이 교차 실행될 수 있음(주석)

```
function callAsync<T>(fn: NativeFunction, ...args: unknown[]): Promise<T> {
  fn.async(...args, (err, result) => ...)
```

