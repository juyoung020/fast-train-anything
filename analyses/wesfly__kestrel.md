# wesfly/kestrel 분석

- 커밋 86cba907d341b50336ea6e04e205edf29f24d021 / 별 87 / Rust / relevance: partial

## 개요
Bevy 게임 엔진 비행 시뮬. 물리는 avian3d, 비행 모델은 avian_fdm 크레이트(외부). 학습 고속화와는 거리가 있으나 큰 월드 좌표 정밀도, 비동기 자산 생성, 빌드 프로필이 참고할 만하다.

## 기법
1. **격자 상대 좌표** (`big_space_compatibility.rs`): 100 m 셀 + 국소 좌표, 물리와 양방향 동기화.
2. **비동기 지형 타일** (`scenery/terrain.rs`): AsyncComputeTaskPool 태스크로 메시·충돌체, Arc<DashMap> 타일 캐시.
3. **빌드 프로필** (`Cargo.toml`): release fat LTO, codegen-units 1; dev 는 의존성만 opt-level 3 + dynamic_linking.

## 학습에 쓰는 법
넓은 공역 공중전 시뮬 fp32 구현 시 상대 좌표, 학습용 바이너리는 LTO 빌드.

## 출처
- https://github.com/wesfly/kestrel/blob/86cba907d341b50336ea6e04e205edf29f24d021/src/big_space_compatibility.rs
- https://github.com/wesfly/kestrel/blob/86cba907d341b50336ea6e04e205edf29f24d021/src/scenery/terrain.rs
- https://github.com/wesfly/kestrel/blob/86cba907d341b50336ea6e04e205edf29f24d021/Cargo.toml
