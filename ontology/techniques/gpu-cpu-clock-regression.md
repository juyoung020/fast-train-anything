# GPU 타임스탬프를 CPU 시계로 바꿀 때 증분 선형 회귀(Deming) 보정 (`gpu-cpu-clock-regression`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [wolfpld/tracy](../../analyses/wolfpld__tracy.md)

- 근거: [public/tracy/TracyCUDA.hpp · IncrementalRegression, tracyFromCUpti](https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/tracy/TracyCUDA.hpp)
- 학습에 쓰는 법: GPU 커널 구간과 CPU 환경 단계를 한 타임라인에 겹칠 때 오프셋+기울기 둘 다 보정
- 함정: 두 시계의 드리프트가 있어 한 번 오프셋만 빼면 긴 실행에서 GPU 구간이 밀림

```
x_mean += (x - x_mean) / n;  y_mean += (y - y_mean) / n;
xy_scov += (x - x_mean_prev) * (y - y_mean);
float_t slope = (k + sqrt(k * k + 4 * delta * xy_scov * xy_scov)) / (2 * xy_scov);
double y_hat = slope * cuptiTime + intercept;
```

