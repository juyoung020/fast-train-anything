# card: none (4 techniques)

## memory-layout (2)
- immediate-mesh-batching — When drawing thousands of entities in a viewer, gather them into one buffer instead of per-entity draws (repos: 1, evidence: nasa/Mirage.jl) [UI text glyph draw-call batching for rendering; no training-loop effect]
- iterative-butterfly-twiddle-rom — Symmetry cuts the table size to 1/4 and power-of-two indexing uses shifts instead of multiplies - the same principle saves … (repos: 1, evidence: NawfalMotii79/PLFM_RADAR) [FPGA FFT hardware ROM/shift design; not a CPU/GPU training technique]

## training-loop (1)
- recoverable-hot-reload-loop — A reference for hot-reload structures that fix reward and observation code without restarting in long training and visualization loops (repos: 1, evidence: nasa/Mirage.jl) [interactive visualization hot-reload dev loop; not a training speed lever]

## verification (1)
- formal-verification-cdc — A reference that concurrency logic such as asynchronous pipelines (collector/learner thread handshakes) is better covered by property verification than by … (repos: 1, evidence: NawfalMotii79/PLFM_RADAR) [FPGA RTL clock-domain-crossing formal proof; no software training path]
