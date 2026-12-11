# CNCKitchen/meshStep

- 커밋 `42d112de`, 순수 TypeScript(WASM 없음), AGPL-3.0. STEP→메시 변환기. relevance: partial (워커 풀 스케줄링과 벤치 방법론).

## 속도 주장 표
| 모드 | 첫 파일 | 같은 파일 다시 | OCCT 대비 | 출처 |
|---|--:|--:|--:|---|
| deviation-only(삼각형 수 OCCT 와 비슷) | 24.3 s | 18.3 s | ×0.67 | bench/RESULTS.md |
| 기본(최대 모서리 1 %, 삼각형 약 7.7배) | 66.0 s | 56.0 s | ×2.09 | bench/RESULTS.md |

## 기법
- `head-start-before-workers`: 호출 스레드가 싼 면부터 150 ms 동안 혼자 처리한다. 그 안에 못 끝나면 워커를 띄워 비싼 면부터 맡기고, 두 쪽이 양끝에서 만난다. 차가운 워커 기동 비용을 숨기는 구조다.
```ts
const order = Array.from({ length: nF }, (_, i) => i).sort((a, b) => (cost[b]! - cost[a]!) || (a - b));
while (tail >= 0 && !(this.usable() && performance.now() - t0 >= poolTuning.headMs)) meshHere(order[tail--]!);
```
- `shared-prep-once-broadcast`: 공통 전처리(전체 일의 절반)는 한 번만 하고 결과를 전송한다. 3 M 문자 이상 파일은 워커를 미리 띄워 파싱을 겹친다.
- `memory-budget-thread-count`: 워커 수는 min(코어/2, 6, 메모리 예산 ÷ (120 MB + 40 B×문자 수)).
- `deterministic-ordered-merge`: 결과를 모델 순서로 조립하고 trace 를 재생해 직렬 결과와 정확히 같게 만든다.

## 검증·측정
- `matched-accuracy-benchmark`: 같은 공차, 모델마다 새 프로세스, 라이브러리 순서 회전. 속도는 모두 성공한 모델에서만 비교하고, 참조면 두 개 중 가까운 쪽까지 편차를 잰다. 첫 파일과 재변환을 분리하고 최대 RSS 도 기록한다.

## 반면교사
- 실패한 모델까지 속도 비교에 넣으면 실패한 라이브러리가 빠르게 보인다. 이 저장소는 이를 규칙으로 막았다.

## 출처
- https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/src/mesh/pool.ts
- https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/bench/README.md
- https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/bench/RESULTS.md
