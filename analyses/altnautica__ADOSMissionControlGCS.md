# altnautica/ADOSMissionControlGCS
- Browser/desktop ground station (Next.js, Cesium 3D simulation view, FC configuration, missions, fleets). relevance: none.
- Technique for reference: `src/lib/ring-buffer.ts` fixed-capacity ring buffer + bisection over monotonic timestamps (`nearest`, zero allocation), vitest benchmark `tests/bench/*.bench.ts` (fixed-capacity-ring-buffer-nearest, new).
- Source: https://github.com/altnautica/ADOSMissionControlGCS/blob/8b8d195d105855973dbb8b7c679132732628a5f5/src/lib/ring-buffer.ts
