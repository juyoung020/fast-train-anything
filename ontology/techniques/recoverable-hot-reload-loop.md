# 오류를 삼키고 프레임을 건너뛰는 실시간 수정 루프 (`recoverable-hot-reload-loop`)

- 분류: `training-loop`
- 병목: `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/Mirage.jl](../../analyses/nasa__Mirage.jl.md)

- 근거: [src/gui.jl · _invoke_frame!](https://github.com/nasa/Mirage.jl/blob/0b812c44eb382e1d0659ccf133d08c7ce3637ae1/src/gui.jl)
- 학습에 쓰는 법: 장시간 학습·시각화 루프에서 보상·관측 코드를 재시작 없이 고치는 핫 리로드 구조의 참고
- 함정: invokelatest 는 매 프레임 동적 디스패치 비용(추정, 작음)

```
try
    Base.invokelatest(frame!, app)
catch e
    # 같은 오류는 한 번만 로그, 0.1 s 쉬고 다음 프레임
    sleep(0.1)
end
```

