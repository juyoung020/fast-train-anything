# FluidsBench/fluidsbench-submission

## 개요
CFD 대리모델 벤치마크의 제출 규약 저장소다. 볼거리는 `METHODOLOGY.md` 에 정의된 시간 측정 규약이다.

## 속도 주장
없다. 규약을 정의하는 저장소다.

## 기법
- **complete-case-throughput-protocol**
  - 헤드라인 지표는 완전 케이스/s 다.
  - 타이머는 전처리와 H2D 전송을 시작하기 전에 켠다.
  - 측정 구간에는 정규화, 특징 계산, 모든 청크, 역변환, 결과의 호스트 반환, 동기화가 포함된다.
  - 반복 사이에 전처리 결과를 캐시해 일을 줄이는 것은 금지다.
- **allocated-device-seconds-incl-idle**
  - 장치-초는 실제로 할당된 시간을 합산한다. 놀고 있는 장치도 포함한다.
  - 유휴 구간과 재시도는 설명해야 한다.
- **setup-warmup-outside-timer**
  - 로드, 컴파일, 워밍업은 측정에서 빼고 별도로 보고한다.
  - 정밀도, 배치, 워밍업 수, 버전을 선언해야 한다.
- **bench-record-provenance**
  - 체크포인트 SHA-256 과 평가 전에 정한 선택 규칙을 기록한다.
  - 정확한 파라미터 수를 적는다.
  - 가속기를 추측해서 적으면 안 된다.

## 반면교사(규약이 막는 것)
- 커널만 재서 처리량을 주장하는 것
- 전처리를 캐시해 두는 것
- 피크 사용량 × 시간으로 장치 비용을 계산하는 것

## 학습에 쓰는 법
RL·학습 처리량 보고 규약의 본보기다. 전처리와 후처리가 경계 안에 있어야 실제 병목이 드러난다.

## 출처
- https://github.com/FluidsBench/fluidsbench-submission/blob/b5c75604fdb9ad8bf0654dba8c28e146ef3d62af/METHODOLOGY.md
