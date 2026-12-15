Set-Location $PSScriptRoot
cmake -S . -B build -G Ninja | Out-Null; cmake --build build | Out-Null
& .\build\pendulum_pg.exe @args
exit $LASTEXITCODE
