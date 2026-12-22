$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  PneumoSense Bio-Acoustic AI Command Center Launcher   " -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    Write-Error "Python virtual environment not found at $PythonExe"
}

$FrontendDir = Join-Path $ProjectRoot "frontend"
if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "[INFO] Installing frontend dependencies..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    npm install
    Pop-Location
}

Write-Host "[1/3] Starting FastAPI Telemetry Backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
$ApiProc = Start-Process -FilePath $PythonExe -ArgumentList "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory $ProjectRoot -PassThru

Write-Host "[2/3] Starting Vite React Command Center on http://localhost:5173 ..." -ForegroundColor Green
$UiProc = Start-Process -FilePath "cmd.exe" -ArgumentList "/c", "npm run dev" -WorkingDirectory $FrontendDir -PassThru

try {
    Write-Host "[3/3] Waiting for servers before opening browser..." -ForegroundColor Cyan
    Start-Sleep -Seconds 4
    Start-Process "http://localhost:5173"
    Write-Host "Command Center running at http://localhost:5173 (Press Ctrl+C or close this window to stop)." -ForegroundColor Cyan
    Wait-Process -Id $ApiProc.Id, $UiProc.Id
}
finally {
    if ($ApiProc -and -not $ApiProc.HasExited) { Stop-Process -Id $ApiProc.Id -Force -ErrorAction SilentlyContinue }
    if ($UiProc -and -not $UiProc.HasExited) { Stop-Process -Id $UiProc.Id -Force -ErrorAction SilentlyContinue }
}
