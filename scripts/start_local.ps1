$ErrorActionPreference = 'Stop'
$statusUrl = 'http://127.0.0.1:8000/api/status'

try {
    $status = Invoke-RestMethod -Uri $statusUrl -TimeoutSec 3
    if ($status.model_loaded) {
        exit 0
    }
} catch {
    # The local service is not running yet; start it below.
}

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    exit 1
}

$stdoutPath = Join-Path $projectRoot 'kaser-server.log'
$stderrPath = Join-Path $projectRoot 'kaser-server-error.log'
Start-Process -FilePath $python `
    -ArgumentList @('-m', 'uvicorn', 'inference.server:app', '--host', '127.0.0.1', '--port', '8000') `
    -WorkingDirectory $projectRoot `
    -RedirectStandardOutput $stdoutPath `
    -RedirectStandardError $stderrPath `
    -WindowStyle Hidden
