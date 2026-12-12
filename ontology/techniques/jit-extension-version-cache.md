# 장치별 C++/CUDA 확장을 첫 사용 시 torch.utils.cpp_extension.load 로 JIT 빌드하고 빌드 디렉터리에 torch 버전 파일을… (`jit-extension-version-cache`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `recompilation`
- 사용 저장소: 1개

다른 이름: 장치별 C++/CUDA 확장을 첫 사용 시 torch.utils.cpp_extension.load 로 JIT 빌드하고 빌드 디렉터리에 torch 버전 파일을 남겨 버전이 바뀔 때만 재빌드

## 사례

### [huggingface/optimum-quanto](../../analyses/huggingface__optimum-quanto.md)

- 근거: [optimum/quanto/library/extensions/extension.py · Extension.lib](https://github.com/huggingface/optimum-quanto/blob/d0b252b64a93df68594cf8674818df509737c77b/optimum/quanto/library/extensions/extension.py)
- 학습에 쓰는 법: 학습 코드의 커스텀 커널은 버전 키 디스크 캐시로 매 실행 재컴파일을 피한다
- 함정: torch 버전만 키로 쓰므로 CUDA 툴킷·GPU 아키텍처가 바뀌면 낡은 빌드를 쓸 수 있음(추정)

```
if pytorch_build_version != torch.__version__:
    shutil.rmtree(self.build_directory)
self._lib = load(..., build_directory=self.build_directory, ...)
```

