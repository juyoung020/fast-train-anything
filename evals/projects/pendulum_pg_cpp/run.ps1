# Reference training run (C++, CPU). Builds once, then runs; extra args pass through.
Set-Location $PSScriptRoot
cmake -S . -B build -G Ninja | Out-Null; cmake --build build | Out-Null
& .\build\pendulum_pg.exe @args
exit $LASTEXITCODE
