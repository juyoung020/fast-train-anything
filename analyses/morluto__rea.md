# morluto/rea — relevance: none
commit `6c8c76ac9b8afa1808a40ac66259c5397a029602`. "Reverse Engineer Anything": 코딩 에이전트에 네이티브 바이너리·JS/Electron·.NET·웹 분석 도구를 MCP로 연결(npm rea-agents, 11k 파일 모노레포).
학습·시뮬 계산 없음. 일반 기법: `scripts/ci/portable-build-cache.mjs` 가 Turbo 작업 해시별 산출물(.tar.zst, meta, manifest)을 CI 캐시로 이식(content-hash-build-cache), 검증 스크립트에 분석 시간 예산·타임아웃 검사.
출처: https://github.com/morluto/rea/blob/6c8c76ac9b8afa1808a40ac66259c5397a029602/scripts/ci/portable-build-cache.mjs , https://github.com/morluto/rea/blob/6c8c76ac9b8afa1808a40ac66259c5397a029602/README.md
