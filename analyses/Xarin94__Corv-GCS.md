# Xarin94/Corv-GCS — relevance: none
commit `4532a304e8480df1e09f2ce5622dcad52f285a61`. 3D 지상국, Electron/JS → Qt/QRhi C++ 이식(`docs/IMPLEMENTATION.md`, 이탈리아어).
학습·시뮬 계산 없음. 일반 기법: 데이터 단일 소유 스레드(link 스레드만 소켓, render 스레드만 GPU) + 불변 스냅샷 발행 + 명령 큐(single-writer-snapshot-threads 새 기법), 지형 풀 최대 4 스레드, `libs/core/LruCache.h` 용량 1500 + 축출 콜백으로 GPU 텍스처 해제(lru-cache-evict-callback 새 기법).
출처: https://github.com/Xarin94/Corv-GCS/blob/4532a304e8480df1e09f2ce5622dcad52f285a61/docs/IMPLEMENTATION.md , https://github.com/Xarin94/Corv-GCS/blob/4532a304e8480df1e09f2ce5622dcad52f285a61/libs/core/LruCache.h
