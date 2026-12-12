# 수식 모드 전환 시 CUDA 가 있으면 forward 를 torch.compile(mode="reduce-overhead") 로 자동 감쌈 (`auto-compile-reduce-overhead`)

- 분류: `jit-compilation`
- 병목: `launch-overhead`, `python-overhead`
- 사용 저장소: 1개

다른 이름: 수식 모드 전환 시 CUDA 가 있으면 forward 를 torch.compile(mode="reduce-overhead") 로 자동 감쌈, 실패하면 원래 forward 유지

## 사례

### [astroautomata/SymTorch](../../analyses/astroautomata__SymTorch.md)

- 근거: [src/symtorch/SymbolicModel.py · switch_to_symbolic (self.forward = torch.compile(self.forward, mode="reduce-overhead", fullgraph=False))](https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/src/symtorch/SymbolicModel.py)
- 학습에 쓰는 법: 작은 원소별 연산이 줄줄이 이어진 수식 forward 는 컴파일과 CUDA graph 로 런치 비용을 없앤다.
- 함정: CUDA 가 있을 때만 켜지고 끄는 옵션이 없다(코드 TODO). CPU 와 GPU 의 성능 비교가 서로 다른 경로를 잰다.
- 함정: reduce-overhead 는 CUDA graph 를 쓰므로 입력 shape 이 바뀌면 재캡처된다.

