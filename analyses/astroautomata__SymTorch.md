# astroautomata/SymTorch

## 개요
PyTorch 모델의 블록(nn.Module 또는 함수)을 PySR 기호 회귀 수식으로 증류해 같은 자리에서 교체하는 라이브러리다. 핵심은 `SymbolicModel` 하나다. 주목적은 해석성이지만, 작은 MLP 블록을 수식으로 바꿨을 때의 추론 가속을 재는 벤치 스크립트가 들어 있다. 관련도 partial: 환경 안 작은 학습 대리모델을 닫힌 수식으로 바꿔 가볍게 만드는 아이디어 정도를 참고할 수 있다.

## 속도 주장 표
| 주장 | 출처 | 비고 |
|---|---|---|
| (수치 없음) | benchmarking/benchmark_symbolicmodel.py | MLP 모드와 수식 모드의 시간 비를 출력하는 스크립트만 있고, 결과 값은 저장소에 없다 |

## 기법
- **symbolic-distillation-layer-replacement** (신규): forward hook 으로 블록 입출력을 잡는다(`_capture_layer_output`). PySR 로 출력 차원별 수식을 찾은 뒤 `lambdify(vars, expr, "torch")` 로 장치 위에서 바로 실행되는 함수를 만들어 `forward` 를 교체한다(`switch_to_symbolic`).
- **auto-compile-reduce-overhead** (신규): 수식 모드로 바꿀 때 CUDA 가 있으면 forward 를 `torch.compile(mode="reduce-overhead")` 로 감싼다. 실패하면 원래 forward 를 그대로 쓴다. 끄는 옵션은 없다(코드에 TODO 로 남아 있음).
- **distill-io-cache** (신규): 같은 입력과 파라미터로 distill 을 다시 부르면 저장해 둔 입출력을 재사용한다(`_check_cache_hit`).
- **measure-warmup-batch-sync** (재사용): `pinn_timing.py::time_forward_pass` 는 warm-up 10회 뒤 100회 묶음의 앞뒤에서만 sync 한다.

## 검증·측정
- tests/SymbolicModel_tests.py: 증류, 모드 전환, 저장/불러오기 단위 테스트.
- 벤치: 은닉층 3개·폭 4인 MLP 의 hidden_layers 를 교체한 뒤 두 모드를 각각 100회 실행해 평균을 비교한다. SLURM ampere GPU 1장에서 돌린다.

## 반면교사
- benchmark_symbolicmodel.py 는 반복마다 cuda.synchronize 를 호출해 동기화 비용이 측정에 섞인다.
- pinn_timing.py 는 존재하지 않는 `SymbolicMLP` 를 import 하고 정의되지 않은 `MLP_SR` 을 쓴다. `__init__` 은 SymbolicModel 만 내보내므로 실행되지 않는다.
- 수식 모드 forward 는 출력 차원마다 파이썬 루프를 돌고 torch.stack 으로 합친다. 컴파일은 CUDA 가 있을 때만 켜지므로 CPU 와 GPU 측정이 서로 다른 경로를 잰다.

## 출처
- https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/src/symtorch/SymbolicModel.py
- https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/src/symtorch/__init__.py
- https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/benchmarking/benchmark_symbolicmodel.py
- https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/benchmarking/submit_benchmark.sh
- https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/case_studies/pinn_demo/pinn_timing.py
- https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/tests/SymbolicModel_tests.py
