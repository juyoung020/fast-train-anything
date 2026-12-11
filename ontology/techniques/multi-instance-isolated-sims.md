# 평가마다 UUID 임시 디렉터리에 XFOIL 작업 폴더 복사 후 실행·삭제 (`multi-instance-isolated-sims`)

- 분류: `cpu-parallel`
- 병목: `correctness-risk`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: INSTANCE 번호로 도커 네트워크·서브넷·컨테이너 이름을 분리해 병렬 시뮬 / 평가마다 UUID 임시 디렉터리에 XFOIL 작업 폴더 복사 후 실행·삭제

## 사례

### [JacopoPan/aerial-autonomy-stack](../../analyses/JacopoPan__aerial-autonomy-stack.md)

- 근거: [aas-gym/src/aas_gym/aas_env.py · SIM_SUBNET / SIM_CONT_NAME (INSTANCE)](https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/aas-gym/src/aas_gym/aas_env.py), [start_here/gym_run.py · vectorenv-speedup](https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/start_here/gym_run.py)
- 학습에 쓰는 법: 무거운 SITL 환경은 인스턴스를 네트워크 격리해 AsyncVectorEnv 로 병렬화한다.
- 함정: AsyncVectorEnv 를 위해 남은 컨테이너 강제 정리 필요(force_container_cleanup)
- 함정: 리셋은 컨테이너 재시작 + 80초 비일시정지 실행 - 에피소드 리셋 비용이 매우 큼

```
self.SIM_SUBNET = f"{sim_parts[0]}.{int(sim_parts[1]) + self.INSTANCE}"
self.SIM_CONT_NAME = f"simulation-container-inst{self.INSTANCE}"
```

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- 근거: [airfoil_wrapper.m · copyfile(airfoil_source_dir, i_string) / rmdir(i_string,'s')](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoil_wrapper.m)
- 학습에 쓰는 법: 파일 기반 외부 솔버를 병렬로 돌릴 때 작업 디렉터리 충돌 방지
- 함정: 평가마다 디렉터리 통째 복사(xfoil 실행파일 포함)와 삭제 — 파일 I/O 오버헤드

