# CppAD 테이프를 C 소스로 생성해 -Ofast 컴파일한 동적 라이브러리로 평가 (`ad-tape-codegen-compiled-lib`)

- 분류: `codegen`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- 근거: [include/pinocchio/src/codegen/cppadcg/algorithm/code-generator-base.hxx · CodeGenBase::compileLib / loadLib / existLib](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/codegen/cppadcg/algorithm/code-generator-base.hxx), [benchmark/timings-cppad-jit.cpp · toBIN / toJIT](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/benchmark/timings-cppad-jit.cpp)
- 학습에 쓰는 법: 고정 로봇 모델의 동역학·야코비안을 한 번 기호 추적해 분기 없는 직선 C 코드로 만들고 캐시하면 매 스텝 평가가 템플릿 일반 코드보다 빨라진다
- 함정: -Ofast는 IEEE 규칙을 깨므로 참조 구현과 비트 일치하지 않을 수 있다
- 함정: existLib로 이미 만든 라이브러리를 재사용하므로 모델이 바뀌면 캐시 무효화를 직접 챙겨야 한다(추정)

```
void compileLib(const std::string & gcc_path = "/usr/bin/gcc",
                const std::string & compile_options = "-Ofast")
{ CppAD::cg::GccCompiler<Scalar> compiler(gcc_path);
  compile_flags[0] = compile_options; ...
  dynamicLibManager_ptr->createDynamicLibrary(compiler, false); }
```

