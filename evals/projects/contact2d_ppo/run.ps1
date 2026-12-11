# Reference training run (CPU, numpy). Extra args pass through, e.g. ./run.ps1 --seed 1 --log-csv run.csv
Set-Location $PSScriptRoot
python train.py @args
exit $LASTEXITCODE
