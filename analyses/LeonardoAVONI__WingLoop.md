# LeonardoAVONI/WingLoop 분석 (relevance: partial)
ASWING(유연 항공기 해석)을 subprocess stdin/stdout으로 구동해 Python/MATLAB/Simulink 제어와 폐루프로 잇는 도구. 커밋 `a518baf`. 속도 주장 없음.

## 기법
1. **K 스텝 묶음 공동 시뮬** (README "chunks of K timesteps") — 외부 프로세스 왕복 횟수 축소, 학습의 action repeat와 같은 맞교환.
2. **파일 끝 표식 동기화** `Aswing_Director.py::send_writefile_command_and_receive` — 크기 안정만으로는 병렬 부하 때 잘린 파일(실제 발생 기록 2026-11-01).

## 반면교사
- 고정 `wait_time` busy-wait 폴링, `time.sleep(1e-8)` 스핀, 빌드 산출물 커밋.

## 출처
- https://github.com/LeonardoAVONI/WingLoop/blob/a518baff554958327f05a3b633f538789bea13fc/WingLoop_Library/Aswing_Director.py
- https://github.com/LeonardoAVONI/WingLoop/blob/a518baff554958327f05a3b633f538789bea13fc/README.md
