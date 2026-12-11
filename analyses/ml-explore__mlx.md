# ml-explore/mlx 분석

## 개요
Apple 실리콘용 배열 프레임워크. 지연 평가, 함수 변환(grad·vmap·compile), 통합 메모리, Metal "steel" GEMM과 양자화 커널. 커밋 `245dac1`.

## 속도 주장
저장소 안 고정 수치 없음.

## 기법
1. **장치·형상별 GEMM 타일 표** (`mlx/backend/metal/matmul.cpp::GEMM_TPARAM_MACRO`). 소형(g/p)·대형(d) 장치, nt/nn, fp32/half, M·N·batch ≥ 2^20, K 길이로 (bm,bn,bk,wm,wn) 선택.
2. **블록 스위즐** — `swizzle_log`(0~2)로 그리드 재배열.
3. **split-K** (`steel_gemm_splitk_axpby`). 조각 수 = clamp(next_pow2(tk/(tm·tn)), 2, 32).
4. **저비트 qdot** (`kernels/quantized.h::load_vector/qdot`). 입력을 미리 1/4, 1/16 … 으로 나눠 두고 가중치 바이트는 마스크만(시프트 없음). 결과 = scale·accum + sum(x)·bias. 1~8비트(3·5·6비트 포함) 템플릿.
   ```metal
   accum += (x_thread[4*i] * (w[i] & 0x03) + x_thread[4*i+1] * (w[i] & 0x0c) + ...);
   return scale * accum + sum * bias;
   ```
5. **지연 평가 eval 간격** (`docs/src/usage/lazy_evaluation.rst`).
6. **compile 융합 + 캐시** (`docs/src/usage/compile.rst`).
7. **캐싱 할당자** (`allocator.cpp::MetalAllocator::malloc`) — 페이지 정렬, 크기별 재사용, block_limit = min(1.5×권장 작업집합, 0.95×메모리).

## 반면교사
- 스위즐 TODO(장치별 미튜닝).

## 출처
- https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/matmul.cpp
- https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/kernels/quantized.h
- https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/allocator.cpp
- https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/docs/src/usage/lazy_evaluation.rst
- https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/docs/src/usage/compile.rst
