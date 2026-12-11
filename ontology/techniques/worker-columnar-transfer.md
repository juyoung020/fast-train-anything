# 로그 파싱을 워커 스레드로, 결과를 필드별 Float64Array 열로 만들어 transfer(무복사) 반환 (`worker-columnar-transfer`)

- 분류: `postprocessing-reduction`
- 병목: `postprocessing-cost`, `serialization`
- 사용 저장소: 1개

## 사례

### [rubenCodeforges/ardudeck](../../analyses/rubenCodeforges__ardudeck.md)

- 근거: [apps/desktop/src/main/log-worker.ts · toColumns / parentPort.postMessage(..., transfer)](https://github.com/rubenCodeforges/ardudeck/blob/f3f5f2d8f06dacfc1fdd9b1228f70408eaf0c3a5/apps/desktop/src/main/log-worker.ts)
- 학습에 쓰는 법: 학습 로그·궤적 후처리를 별도 워커에서 열 배열로 만들어 무복사로 넘기면 메인 루프가 막히지 않는다.
- 함정: transfer 후 워커 쪽 버퍼는 사용 불가(소유권 이동)

```
const timeUs = new Float64Array(count);
...
transfer.push(cols.timeUs.buffer as ArrayBuffer);
for (const col of Object.values(cols.num)) transfer.push(col.buffer as ArrayBuffer);
parentPort!.postMessage({ type: 'complete', log: serialized, healthResults, summary }, transfer);
```

