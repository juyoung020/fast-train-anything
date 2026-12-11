# rubenCodeforges/ardudeck
- 다중 펌웨어(ArduPilot·PX4·Betaflight·iNav) Electron 지상국. relevance: none.
- 참고 기법 하나: `apps/desktop/src/main/log-worker.ts` — 비행 로그 파싱을 worker_threads 로 분리, 필드별 Float64Array 열로 바꿔 `postMessage(..., transfer)` 무복사 반환 (worker-columnar-transfer, 신규).
- 출처: https://github.com/rubenCodeforges/ardudeck/blob/f3f5f2d8f06dacfc1fdd9b1228f70408eaf0c3a5/apps/desktop/src/main/log-worker.ts
