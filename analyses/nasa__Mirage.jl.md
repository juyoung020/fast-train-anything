# nasa/Mirage.jl (relevance: none)
An OpenGL/ImGui/GLFW GUI framework for Julia, used in NASA Ames SHERPA. Unrelated to speeding up training or simulation computation.
Worth noting: `src/gui.jl` `_invoke_frame!`: a hot-reload (Revise) loop that catches errors in the user's frame function, logs the same error only once, sleeps 0.1 s and skips. `src/drawing.jl` gathers string glyphs into a single immediate-mode mesh and draws them at once.
No speed claims. Source: https://github.com/nasa/Mirage.jl/blob/0b812c44eb382e1d0659ccf133d08c7ce3637ae1/src/gui.jl
