# 2000종 이상의 ASCII 열역학·수송 물성 입력(thermo.inp (`precompiled-binary-thermo-db`)

- 분류: `preprocessing-reduction`
- 병목: `preprocessing-cost`, `serialization`
- 사용 저장소: 1개

다른 이름: 2000종 이상의 ASCII 열역학·수송 물성 입력(thermo.inp, trans.inp)을 빌드 시 unformatted 이진 DB(thermo.lib, trans.lib)로 사전 컴파일

## 사례

### [nasa/cea](../../analyses/nasa__cea.md)

- 근거: [source/database_compile.f90 · compile_thermo_database](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/database_compile.f90), [source/database_compile.f90 · compile_transport_database](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/database_compile.f90)
- 학습에 쓰는 법: 대규모 물성·화학종 테이블을 사용하는 시뮬레이터 초기화에서 반복적인 텍스트 파싱 전처리 비용을 제거한다.
- 함정: Fortran unformatted 이진 파일은 컴파일러·엔디안 간 이식성이 떨어지므로 배포 휠·플랫폼 빌드 시 대상 환경에 맞춰 생성해야 함

```
open(newunit=iothm, file='thermo.lib', status='replace', action='write', form='unformatted')
call utherm(ioinp, ioout, iosch, iothm, ok)
```

