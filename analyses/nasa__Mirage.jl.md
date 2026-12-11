# nasa/Mirage.jl (relevance: none)
Julia 용 OpenGL/ImGui/GLFW GUI 프레임워크, NASA Ames SHERPA 에서 사용. 학습·시뮬 계산 고속화와 무관.
참고할 점: `src/gui.jl` `_invoke_frame!` — 사용자 프레임 함수 오류를 잡아 같은 오류는 한 번만 로그하고 0.1 s 쉬며 건너뛰는 핫 리로드(Revise) 루프. `src/drawing.jl` 은 문자열 글리프를 즉시 모드 메시 하나에 모아 한 번에 그림.
속도 주장 없음. 출처: https://github.com/nasa/Mirage.jl/blob/0b812c44eb382e1d0659ccf133d08c7ce3637ae1/src/gui.jl
