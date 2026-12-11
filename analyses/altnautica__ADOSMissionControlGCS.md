# altnautica/ADOSMissionControlGCS
- 브라우저/데스크톱 지상국(Next.js, Cesium 3D 시뮬 뷰, FC 설정·미션·함대). relevance: none.
- 참고 기법: `src/lib/ring-buffer.ts` 고정 용량 링버퍼 + 단조 타임스탬프 이분 탐색(`nearest`, 할당 0), vitest 벤치 `tests/bench/*.bench.ts` (fixed-capacity-ring-buffer-nearest, 신규).
- 출처: https://github.com/altnautica/ADOSMissionControlGCS/blob/8b8d195d105855973dbb8b7c679132732628a5f5/src/lib/ring-buffer.ts
