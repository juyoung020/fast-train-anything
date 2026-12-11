# acados 생성 C 솔버로 MPC 실행 (`model-codegen-compiled-solver`)

- 분류: `codegen`
- 병목: `python-overhead`, `wallclock-eval-cost`
- 사용 저장소: 3개 · 씨앗 목록에 없는 새 기법

다른 이름: CasADi OCP 기술에서 C/C++ 를 생성·컴파일해 OcpAbstract 직접 구현 .so 로 로드 / OCP 전체(솔버 포함)를 CasADi CodeGenerator 로 C 생성 후 공유 라이브러리로 컴파일 / acados 생성 C 솔버로 MPC 실행

## 사례

### [learnsyslab/safe-control-gym](../../analyses/learnsyslab__safe-control-gym.md)

- 근거: [safe_control_gym/controllers/mpc/mpc_acados.py · MPC_ACADOS](https://github.com/learnsyslab/safe-control-gym/blob/6b5391d014f36fdfa0f9d22d92c77387e5274308/safe_control_gym/controllers/mpc/mpc_acados.py)
- 학습에 쓰는 법: 학습 중 반복 호출되는 MPC 를 코드 생성 솔버로 바꿔 파이썬 IPOPT 대비 호출 비용을 줄인다.

### [meco-group/fatrop](../../analyses/meco-group__fatrop.md)

- 근거: [fatropgen/fatropgen/ocp_codegen.py · ocp_codegen](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/fatropgen/fatropgen/ocp_codegen.py), [fatropgen/README.md · fatropgen](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/fatropgen/README.md)
- 학습에 쓰는 법: 기호 모델에서 함수·도함수 C 코드를 생성해 인터프리터 계층 없이 솔버 루프에 연결
- 함정: 빌드 때 Fatrop+BLASFEO 링크, 런타임 dlopen — 배포 환경 경로 설정 필요

```
# turns a CasADi-described OCP into a compiled Fatrop solver implementing
# fatrop::OcpAbstract directly (no Opti / nlpsol layer).
```

### [meco-group/impact](../../analyses/meco-group__impact.md)

- 근거: [impact/mpc.py · MPC.export](https://github.com/meco-group/impact/blob/f658034303766f73b92fe3517a38b0f7e50bb945/impact/mpc.py)
- 학습에 쓰는 법: MPC 교사·전문가 정책을 학습 파이프라인에 붙일 때 파이썬 CasADi 호출 대신 생성 C 라이브러리를 ctypes 로 불러 호출 오버헤드를 없앤다.
- 함정: 코드 생성이 안 되는 부품이 있으면 조용히 casadi 직렬화(.casadi)+런타임 로더로 폴백한다(use_codegen=None 일 때)

```
cg = CodeGenerator(name+"_codegen", options)
cg.add(ocpfun)
cg.generate(build_dir_abs+os.sep)
...
if "cannot be code generated" in f.read() or "#error" in data:
    use_codegen = False      # 직렬화된 .casadi 로 폴백
```

