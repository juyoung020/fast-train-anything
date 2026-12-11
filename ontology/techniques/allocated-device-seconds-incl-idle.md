# 장치-초는 측정 구간 안 실제 할당 장치 시간을 합산(유휴 할당 포함), 피크×시간 아님, 동시성·유휴 구간·재시도 설명 (`allocated-device-seconds-incl-idle`)

- 분류: `measurement`
- 병목: `gpu-idle`, `measurement-error`
- 사용 저장소: 1개

## 사례

### [FluidsBench/fluidsbench-submission](../../analyses/FluidsBench__fluidsbench-submission.md)

- 근거: [METHODOLOGY.md · aggregate_device_time_seconds](https://github.com/FluidsBench/fluidsbench-submission/blob/b5c75604fdb9ad8bf0654dba8c28e146ef3d62af/METHODOLOGY.md)
- 학습에 쓰는 법: 다중 GPU 학습 비용을 놀고 있는 할당까지 포함해 세면 GPU 유휴 구간이 숫자로 드러난다.
- 함정: 실패·미완 실행은 처리량 근거가 될 수 없음

