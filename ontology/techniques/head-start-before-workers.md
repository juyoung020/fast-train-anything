# 호출 스레드가 싼 작업부터 먼저 처리하고 headMs(150 ms) 안에 못 끝날 때만 워커를 기동. 이후 워커는 비싼 쪽 끝 (`head-start-before-workers`)

- 분류: `scheduling-batching`
- 병목: `launch-overhead`, `load-imbalance`, `tail-latency`
- 사용 저장소: 1개

다른 이름: 호출 스레드가 싼 작업부터 먼저 처리하고 headMs(150 ms) 안에 못 끝날 때만 워커를 기동. 이후 워커는 비싼 쪽 끝, 호출 스레드는 싼 쪽 끝에서 와서 만난다

## 사례

### [CNCKitchen/meshStep](../../analyses/CNCKitchen__meshStep.md)

- 근거: [src/mesh/pool.ts · poolTuning.headMs=150 / run (cost[i] = session.faceCost, order 내림차순 정렬, while (... performance.now() - t0 >= poolTuning.headMs) meshHere(order[tail--]))](https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/src/mesh/pool.ts)
- 학습에 쓰는 법: 롤아웃·평가 워커 풀도 작은 작업은 주 스레드에서 끝내고, 큰 작업에만 워커를 깨워 기동 비용을 숨긴다. 비싼 것부터 나눠 주면 꼬리 지연이 줄어든다.
- 함정: 워커는 모델을 다시 읽고 메셔도 다시 컴파일하므로 차갑게 시작한다. 1초 미만인 모델은 워커를 써도 이득이 없다(주석)
- 함정: 비용 추정(faceCost)이 틀리면 양끝이 만나는 지점의 균형이 깨진다

```
const order = Array.from({ length: nF }, (_, i) => i).sort((a, b) => (cost[b]! - cost[a]!) || (a - b));
while (tail >= 0 && !(this.usable() && performance.now() - t0 >= poolTuning.headMs)) meshHere(order[tail--]!);
```

