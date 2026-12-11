# CPU 주파수 거버너·ASLR·SMT 상태를 검사해 잡음 경고, ASLR 끄고 재실행 보조 (`noise-source-warnings`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [google/benchmark](../../analyses/google__benchmark.md)

- 근거: [src/sysinfo.cc · CpuScaling (scaling_governor)](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/src/sysinfo.cc), [docs/reducing_variance.md · MaybeReenterWithoutASLR](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/docs/reducing_variance.md)
- 학습에 쓰는 법: CPU 환경 시뮬 벤치 전 performance 거버너·코어 고정, 결과 JSON에 상태 기록
- 함정: 터보·SMT 형제 스레드가 같은 코어를 쓰면 결과가 흔들림(문서)

```
StrCat("/sys/devices/system/cpu/cpu", cpu, "/cpufreq/scaling_governor");
sudo cpupower frequency-set --governor performance
```

