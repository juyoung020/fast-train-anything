# 참고 문서: Agner Fog — Software optimization resources

출처: https://www.agner.org/optimize/

## 구성(사이트 표기 날짜)
1. Optimizing software in C++ (2026-09-10): 캐시·정렬·분기·벡터화 컴파일러 활용, 함수 다중 버전(CPU 디스패치).
2. Optimizing subroutines in assembly (2025-12-18): 레지스터 할당, 의존 체인 끊기(누산기 여러 개), 루프 언롤.
3. The microarchitecture of Intel, AMD and VIA CPUs (2026-05-23): 포트, μop 캐시, 루프 버퍼, 저장→적재 포워딩 조건.
4. Instruction tables (2025-09-20): 명령별 지연·역처리량·포트. FMA 누산기 수 = 지연 × 처리량을 정하는 근거 자료.
5. Calling conventions (2023-07-01).
- 사이트는 컴파일 결과 확인용으로 Compiler Explorer(Godbolt)를 권한다.

## 연결된 기법
- register-blocked-microkernel (16×6 마이크로커널의 누산기 12개 = FMA 지연 × 포트 2) → salykova__matmul.c.yaml (URL 근거)
- fma-latency-multi-accumulator → ARM-software__acle.yaml
