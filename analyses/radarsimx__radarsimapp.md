# radarsimx/radarsimapp (relevance: none)
An Electron GUI; the simulation engine is a closed radarsimc binary (koffi FFI). App-side techniques are limited to `bridge.ts::callAsync` (native calls on libuv worker threads), `dsp.ts::makeYielder` (10 ms cooperative yielding), and a pure-JS radix-2 FFT.
Almost no material for training speedup. Unit tests are `test/unit/*.test.mts`.
Source: https://github.com/radarsimx/radarsimapp/blob/58b5cc357e8d0af581f96123752c86e0c2ad299f/bridge.ts, https://github.com/radarsimx/radarsimapp/blob/58b5cc357e8d0af581f96123752c86e0c2ad299f/dsp.ts
