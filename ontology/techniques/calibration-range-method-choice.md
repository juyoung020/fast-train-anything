# 활성 범위 보정을 ema(기본)·minmax·iqr(25–75분위, 이상치 강건) 중 선택, 대표 데이터·개수 조절 (`calibration-range-method-choice`)

- 분류: `quantization`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [DEEPX-AI/dx-compiler](../../analyses/DEEPX-AI__dx-compiler.md)

- 근거: [.deepx/toolsets/config-schema.md · calibration_method / calibration_num](https://github.com/DEEPX-AI/dx-compiler/blob/3213281dc77030eeaf4d9d12c058d303a1c7ac05/.deepx/toolsets/config-schema.md), [.deepx/memory/common_pitfalls.md · 3. Calibration Data Must Be Representative](https://github.com/DEEPX-AI/dx-compiler/blob/3213281dc77030eeaf4d9d12c058d303a1c7ac05/.deepx/memory/common_pitfalls.md)
- 학습에 쓰는 법: 정책 int8 배포 보정은 실제 롤아웃 관측에서 뽑고 범위 추정법을 바꿔 정확도 비교
- 함정: 무작위·다른 도메인 이미지로 보정하면 컴파일은 성공해도 정확도 붕괴

```
| "iqr" | Interquartile Range (25th–75th percentile) — more robust to outliers than minmax |
calibration_num defaults to 100; the manual suggests trying several values (e.g. 1, 5, 10, 100, 1000)
```

