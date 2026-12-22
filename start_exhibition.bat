@echo off
setlocal
cd /d "%~dp0"

echo ========================================================
echo   PneumoSense Bio-Acoustic AI Command Center Launcher
echo ========================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo [INFO] Installing frontend dependencies...
    pushd frontend
    call npm install
    popd
)

echo [1/3] Starting FastAPI Telemetry Backend on http://127.0.0.1:8000 ...
start "PneumoSense-API" cmd /k "cd /d "%~dp0" && .\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000"

echo [2/3] Starting Vite React Command Center on http://localhost:5173 ...
start "PneumoSense-UI" cmd /k "cd /d "%~dp0\frontend" && npm run dev"

echo [3/3] Waiting for servers to initialize before opening browser...
timeout /t 4 /nobreak >nul
start "" "http://localhost:5173"

echo.
echo PneumoSense Command Center launched! Close the two server windows to stop.
endlocal
