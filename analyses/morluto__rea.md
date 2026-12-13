# morluto/rea — relevance: none
commit `6c8c76ac9b8afa1808a40ac66259c5397a029602`. "Reverse Engineer Anything": connects native-binary, JS/Electron, .NET and web analysis tools to coding agents via MCP (npm rea-agents, an 11k-file monorepo).
No training or simulation computation. General techniques: `scripts/ci/portable-build-cache.mjs` ports per-Turbo-task-hash outputs (.tar.zst, meta, manifest) to a CI cache (content-hash-build-cache), and the verification scripts check analysis time budgets and timeouts.
Source: https://github.com/morluto/rea/blob/6c8c76ac9b8afa1808a40ac66259c5397a029602/scripts/ci/portable-build-cache.mjs, https://github.com/morluto/rea/blob/6c8c76ac9b8afa1808a40ac66259c5397a029602/README.md
