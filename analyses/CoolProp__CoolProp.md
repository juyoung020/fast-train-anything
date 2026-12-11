# CoolProp/CoolProp 분석 (relevance: partial)
열물성 C++ 라이브러리. 커밋 `fde5289`. 핵심 = 비싼 EOS를 표·저랭크 대리로 바꾸기.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| ~300~400 ns/probe(출력 4개), 임계 패치 안은 수 µs | Web/coolprop/SVDSBTL.rst | Apple Silicon, batched fast_evaluate |
| v4 표 방식 대비 약 4배 | Web/coolprop/Tabular.rst | 저수준 API |

## 기법
1. **BICUBIC/TTSE 표 보간** `src/Backends/Tabular/` — 균등(로그) 격자 이분 탐색, 16x16 사전 역행렬, 기본 200x200. 임계 근처 셀이 거침.
2. **SVDSBTL: 영역 지도 + 저랭크 SVD** — 3~7개 영역, 200x800 격자 rank 20, 모드별 3차 Hermite(C1/C2), 밀도·수송은 로그 변환, 카스프는 사각 패치만 원 백엔드. 디스크 7~14 MB, 메모리 캐시 512 MB 상한.
3. **상태 없는 배치 평가** `fast_evaluate`.
4. **표 디스크 캐시** msgpack+zlib, 해상도 변경 시 재생성.

## 학습에 쓰는 법
공력·추진 표를 저랭크로 압축해 GPU 캐시에, 특이 구간만 정밀 모델. 표 생성은 해시 캐시.

## 반면교사
고수준 API 오버헤드가 표 이득을 지움.

## 출처
- https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/Web/coolprop/SVDSBTL.rst
- https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/Web/coolprop/Tabular.rst
- https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/src/Backends/Tabular/BicubicBackend.h
