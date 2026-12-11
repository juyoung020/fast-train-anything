# meta-pytorch/torchtune — PyTorch 네이티브 후학습 (개발 종료)

## 개요
2025년 개발이 종료됐지만 메모리 최적화 구현·문서가 교과서급. docs/source/tutorials/memory_optimizations.rst 가 기법 표, torchtune/training/_activation_offloading.py 가 스트림 겹침 오프로드의 정석 구현.

## 기법
- **활성 오프로드(OffloadActivations)**: saved_tensors_hooks. 순전파: s1(통신 스트림)이 s0 를 기다린 뒤 pinned CPU 로 non_blocking 복사, 이벤트 기록, 최근 max_fwd_stash_size(5)개는 GPU 에 남겨 겹침 확보. 역전파: s1 에서 .to(gpu, non_blocking) 시작 → s0.wait_stream(s1), autograd 노드가 바뀌면 이전 노드 텐서 해제, 뷰가 살아 있으면 record_stream 으로 해제 지연, 끝에 queue_callback 으로 정리. min_offload_size 1KB.
- **청크 출력 투영 CE**: LM 헤드를 청크 안에서 적용, compute_cross_entropy 만 컴파일(청크까지 컴파일하면 메모리↑).
- **층 단위 컴파일**: 같은 블록 재사용으로 컴파일 시간 단축.
- **OptimizerInBackward**: 기울기 나오면 즉시 스텝(누적 불가).
- **CPUOffloadOptimizer / 저정밀 옵티마이저**: CPU 스텝이 병목 → bf16·큰 배치로 상각. PagedAdamW8bit(절감 큼) 대 torchao AdamW8bit(빠름).

## 반면교사
QLoRA 는 LoRA 보다 느리다(메모리 여유 있으면 LoRA). 청크+CE 통째 컴파일.

## 출처
- https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/docs/source/tutorials/memory_optimizations.rst
- https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/torchtune/training/_activation_offloading.py
- https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/torchtune/modules/loss/cross_entropy_loss.py
- https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/torchtune/training/_compile.py
