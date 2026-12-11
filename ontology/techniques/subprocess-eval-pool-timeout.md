# 평가를 독립 프로세스로 동시 N개 실행, 머신파일 코어 분배, 시간 초과 시 kill하고 폴더 보존 (`subprocess-eval-pool-timeout`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`, `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/GlennOPT](../../analyses/nasa__GlennOPT.md)

- 근거: [glennopt/base/optimizer.py · Optimizer.evaluate_population](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/base/optimizer.py), [glennopt/helpers/parallel_settings.py · parallel_settings](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/helpers/parallel_settings.py)
- 학습에 쓰는 법: 오래 걸리는 평가(시뮬·학습 실행)는 시간 상한으로 꼬리 지연을 자르고 실패로 기록.
- 함정: 실행 중인 프로세스마다 sleep(0.1)을 호출해 폴링 지연이 동시 실행 수에 비례
- 함정: stdout=PIPE로 띄우고 실행 중에는 읽지 않아 출력이 많으면 파이프가 차서 멈출 위험(추정)

```
while (len(pid_list)==n_evalulations): # Pause any new executions once we reach maximum
    if self.__check_process_running__(p):
        time.sleep(0.1)
        if (time.perf_counter() - start_time)/60 > self.parallel_settings.execution_timeout:
            os.kill(pid, signal.SIGTERM)
```

