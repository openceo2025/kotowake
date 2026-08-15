param(
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot ".."))
$wslRepo = "/mnt/c" + $repo.Path.Substring(2).Replace("\", "/")

Write-Host "KOTOWAKE chat を WSL2 で起動します: http://127.0.0.1:$Port/"
wsl.exe -d Ubuntu-22.04 --cd $wslRepo -- .venv/bin/python scripts/chat_server.py --host 127.0.0.1 --port $Port
exit $LASTEXITCODE
