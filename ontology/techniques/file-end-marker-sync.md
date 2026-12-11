# 외부 프로그램이 쓴 파일을 크기 안정 + 끝 표식 둘 다로 완료 판정 (`file-end-marker-sync`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LeonardoAVONI/WingLoop](../../analyses/LeonardoAVONI__WingLoop.md)

- 근거: [WingLoop_Library/Aswing_Director.py · send_writefile_command_and_receive, _ends_with](https://github.com/LeonardoAVONI/WingLoop/blob/a518baff554958327f05a3b633f538789bea13fc/WingLoop_Library/Aswing_Director.py)
- 학습에 쓰는 법: 외부 시뮬 병렬 수집 시 출력 완료를 명시 표식으로 확인해 조용한 데이터 오염 방지
- 함정: 크기 안정만 보면 병렬 부하 때 잘린 파일을 읽어 표본 손실·중복

```
# Under CPU load (parallel ASWING runs) a write can pause longer than the size-check interval,
# and the size test alone then returns a truncated file (seen 2026-11-01: spurious "not converged"
# steps and lost/duplicated samples after WingLoop's retry).
```

