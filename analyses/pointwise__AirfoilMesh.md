# pointwise/AirfoilMesh (relevance: none)
A single Glyph (Tcl/Tk) GUI script for the commercial Pointwise meshing tool. It creates a NACA 4-digit airfoil or reads a coordinate file (format auto-detected, sharp trailing edges are blunted) and builds a boundary-layer mesh.
Mesh generation is nothing more than calling Pointwise's internal `ExtrusionSolver` (`AirfoilMesh.glf` airfoilMesh part: NormalInitialStepSize, SpacingGrowthFactor, StopAtHeight). No speedup techniques or speed claims.
Source: https://github.com/pointwise/AirfoilMesh/blob/c805cae5885d8c50993a3028c0f3e3e8cdede989/AirfoilMesh.glf
