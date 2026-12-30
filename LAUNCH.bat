@echo off
echo =============================================
echo   HOT-Step 9000 CPP - Production
echo =============================================
echo.

REM Check dependencies are installed
if not exist "%~dp0server\node_modules" (
    echo ERROR: Server dependencies not installed.
    echo        Run install.bat first, or: cd server ^& npm install
    echo.
    pause
    exit /b 1
)

REM Build UI if dist doesn't exist
if not exist "%~dp0ui\dist" (
    if not exist "%~dp0ui\node_modules" (
        echo ERROR: UI dependencies not installed.
        echo        Run install.bat first, or: cd ui ^& npm install
        echo.
        pause
        exit /b 1
    )
    echo Building UI...
    cd /d "%~dp0ui"
    call npm run build
)

REM Refuse to start a second server when something already holds the port
REM (SERVER_PORT, default 3001). Runs once, before the restart loop, so it
REM never trips on this launcher's own server. Names the holder's pid and start time.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\port-guard.ps1"
if errorlevel 1 (
    echo.
    pause
    exit /b 1
)

REM Start server (which spawns ace-server) with restart loop
cd /d "%~dp0server"
echo Starting server...

REM Open browser if no existing tab is found
if not defined HOTSTEP_NO_BROWSER start /MIN "" node "%~dp0open-browser-if-needed.mjs" "http://localhost:3001/"

:loop
call npx tsx src/index.ts
if exist "%~dp0.restart-requested" (
    del "%~dp0.restart-requested"
    echo.
    echo [HOT-Step] Restarting server...
    timeout /t 2 /nobreak > nul
    if exist "%~dp0.server-install-requested" (
        echo [HOT-Step] Installing server dependencies...
        call npm ci
        if errorlevel 1 (
            echo [HOT-Step] Server install failed. Run: cd /d "%~dp0server" ^& npm ci
            exit /b 1
        )
        del "%~dp0.server-install-requested"
    )
    goto loop
)
