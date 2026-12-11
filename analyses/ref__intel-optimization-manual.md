# 참고 문서: Intel 64 and IA-32 Architectures Optimization Reference Manual

출처:
- https://www.intel.com/content/www/us/en/developer/articles/technical/intel64-and-ia32-architectures-optimization.html
- 변경 문서 051판(2026-10): https://cdrdv2-public.intel.com/930023/355308-051-optimization-reference-manual-changes-doc.pdf
- 예제 코드: intel/optimization-manual (보관됨, 0BSD)

## 요점(예제 코드로 확인한 장)
- AVX-512:
  - opmask 제로 마스킹 대 병합 마스킹(병합은 이전 값 의존이 생긴다), 마스크로 꼬리 처리.
  - `vrcp14ps/pd` + FMA Newton-Raphson 1회로 나눗셈·제곱근을 정밀도만큼만 계산한다.
- AoS↔SoA: 셔플·permute로 전치해 구조체 배열을 SIMD 친화 레이아웃으로 바꾼다.
- AMX: 타일 레지스터(TILECFG, 16행×64B)에 `tdpbf16ps`/`tdpbssd` 로 타일 GEMM. 타일 적재 순서와 버퍼 재사용이 핵심.
- VNNI: `vpdpbusd` 로 int8 내적 4개를 한 명령에 누적한다.
- CPU 기능 단계별 커널(cpuid 디스패치).

## 연결된 기법
- reciprocal-newton-raphson, masked-tail-handling, aos-soa-shuffle-transpose, amx-tile-gemm, vnni-dot-product, isa-feature-tiered-kernels → intel__optimization-manual.yaml
