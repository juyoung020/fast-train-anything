# dietmarwo/SQP-craft

## 개요
Rust 로 작성한 SQP 비선형 최적화 해법이다. 볼거리는 `docs/performance-30/RESULTS.md` 의 30회 성능 반복 기록이다. 계획, 측정, 감사, 남은 회귀 공개까지 갖춰 성능 작업 방법론의 본보기로 삼을 만하다.

## 속도 주장
| 항목 | 값 |
|---|---|
| 주 픽스처 4개 기하평균 | 1.247× (orbit20 1.194, orbit40 1.118, separable128 1.204, restoration64 1.504) |
| 튜닝 전 고정한 보류 크기 6개 | 1.15–1.45× |
| 같은 헤시안 반복 QP 배치 | qp-box 34.2×, qp-zero 13.3×, qp-free-dense 5.9× |
| 남은 회귀 | Clarabel orbit-20 230→244 ms, CSR 커널 4% 느려짐 |

## 기법
- **bitwise-key-factor-reuse** (`crates/activeset/src/lib.rs::Work::load`)
  - 헤시안의 패턴과 값이 `to_bits` 기준으로 완전히 같을 때만 Cholesky 분해를 재사용한다.
  - 하나라도 다르면 캐시를 즉시 무효화한다.
  - 회전 전 역행렬은 호출 간 재사용이 확인된 뒤에만 캐시로 승격한다.
- **interleaved-ab-measurement**
  - CPU 스레드 1개 고정, 워밍업 1회 후 새 프로세스로 7회 실행해 중앙값을 쓴다.
  - 원본과 최종판을 같은 하네스로 잰다.
  - 12% 회귀처럼 보였던 측정은 9회 반복으로 다시 재니 1% 미만이었다.
- **frozen-holdout-sizes**: 보류 크기 6개를 튜닝 전에 고정했다.
- **large-paired-result-audit**
  - 17,372쌍을 대조했다. 목적값 최대 차이는 0.0, 외부 반복 수 변화도 없었다.
  - 단, 직접 QP 경로는 CUTEst 문제에서 마지막 비트가 바뀌어 검토 표시가 붙어 있다.
- **thread-oversubscription-guard** (`crates/sqp/src/batch.rs::try_solve_many`)
  - 외부 워커 수 × 내부 스레드 수를 8 이하로 제한한다.
  - 스레드 풀 대신 전용 스레드를 쓴다. 풀을 쓰면 내부 커널이 막혔을 때 같은 스택에서 다른 작업이 시작되기 때문이다.
- **tiled-inverse-bit-identical** (`dense.rs::inverse_panels`): 패널 단위로 블로킹해도 연산 순서를 유지해 결과가 비트 단위로 같다.
- **preflight-memory-budget** (`partitioned.rs`): `check_memory` 로 메모리를 확인하고, fill 예산 안에서 기호 분해 nnz 를 먼저 계산한다.

## 검증·측정
- 독립 KKT 검사(`crates/core/src/kkt.rs`)가 있다.
- 비트 보존 테스트가 있다.
- 원시 표본과 해시를 보관한다.

## 반면교사
없다. 오히려 회귀를 숨기지 않는다. 기본 Clarabel 백엔드에서는 개선이 없다고 스스로 밝혔다.

## 학습에 쓰는 법
학습 속도 최적화를 할 때 그대로 가져다 쓸 절차다.
- 측정: 고정 스레드, 새 프로세스, 중앙값
- 과적합 확인: 보류 설정
- 결과 확인: 대량 짝지은 감사로 결과 동일성 검증
- 재사용: 비트 키로 캐시
- 병렬화: 중첩 스레드 예산 제한

## 출처
- https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/docs/performance-30/RESULTS.md
- https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/activeset/src/lib.rs
- https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/sqp/src/batch.rs
- https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/activeset/src/dense.rs
- https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/sqp/src/partitioned.rs
