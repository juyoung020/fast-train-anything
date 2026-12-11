# fta-prof report

`python .\harness\shim\tfa_record.py --out evals/projects/cartpole_ppo\.tfa/baseline --k 64 --steps-file evals/projects/cartpole_ppo\.tfa/baseline\steps.txt -- python train.py --seed 0 --iters 1000`

- GPU: NVIDIA GeForce RTX 5070 Ti sm_120 driver 610.88 CUDA 13.3
- Measurement: mode trace, wall 0.14 s of budget 60 s, stop: target exited, profiler overhead n/a
- Confidence: low; recording (hold) phase 0.1 s; 26.20 steps/s (whole-run)
- Other GPU processes: 2504  (compute+graphics), 10080 ApplicationFrameHost.exe (compute+graphics), 10148 SystemSettings.exe (compute+graphics), 12788 explorer.exe (compute+graphics), 12956 WindowsTerminal.exe (compute+graphics), 13760 StartMenuExperienceHost.exe (compute+graphics), 15020 ShellHost.exe (compute+graphics), 15724 CrossDeviceResume.exe (compute+graphics), 18004 SearchHost.exe (compute+graphics), 21404 msedgewebview2.exe (compute+graphics), 22852 TextInputHost.exe (compute+graphics), 24244 Discord.exe (compute+graphics), 24780 chrome.exe (compute+graphics), 24980 KakaoWork.exe (compute+graphics), 28212 Kakaowork.CefSharp.BrowserSubprocess.exe (compute+graphics), 29144 ShellExperienceHost.exe (compute+graphics), 31736 copilotapp.exe (compute+graphics), 33292 copilotapphost.exe (compute+graphics), 35724 PhoneExperienceHost.exe (compute+graphics)
- Collectors: nvml, cpu (40 samples)
- note: target exited before evals/projects/cartpole_ppo\.tfa/baseline\truth\DONE appeared
- note: profiler overhead: not reported by collectors
- Steps: 1 (whole-run), median 38168.5 us, GPU busy 0.0% of step time
- Step breakdown: compute 0.0%, copy (not overlapped) 0.0%, copy overlapped 0.0%, GPU idle 0.0%, host sync 0.0%
- Verdict: **minor**

## Findings (severity = fraction of step time)

| # | id | severity | conf | est. gain | where | evidence | action | techniques |
|---|---|---|---|---|---|---|---|---|
| 1 | python-overhead | 10.0% | 0.45 | 6.0% (x1.06) | <module> (<frozen _collections_abc>:827) | 4/4 running samples inside the Python interpreter | vectorise or compile the hot Python function shown in `where` | torch-compile-fullgraph, jit-whole-step, compiled-hotspot-with-python-fallback, env-native-vectorization, cuda-graph-capture |
| 2 | gil-held-while-blocked | 5.0% | 0.50 | 1.5% (x1.02) | tid 38792 | 2/9 Python-thread samples hold the GIL while blocked off-CPU | release the GIL around blocking native calls (Py_BEGIN_ALLOW_THREADS / nogil) or move them off the Python thread |  |

(est. gain = upper bound of step time removed; check with `fta-prof whatif <dir> finding:<id>`)

## Top kernels

| kernel | calls | total us | avg us | SOL |
|---|---|---|---|---|

## GPU idle gaps — what the host was doing (CPU+GPU critical path)

(none)

Files: session.json / session.bin (full), summary.json (agent), trace.perfetto-trace (Perfetto protobuf) and trace.json (Chrome JSON) for ui.perfetto.dev, cpu.folded / gpu.folded + flame-cpu.svg / flame-gpu.svg (flamegraphs).
