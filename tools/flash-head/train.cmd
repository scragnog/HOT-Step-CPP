@echo off
REM Full Flash token head run; log at %OUT%\run.log. Usage: tools\detach.ps1 tools\flash-head\train.cmd
if not defined CORPUS set "CORPUS=F:\hot-step-flash-corpus"
if not defined OUT set "OUT=F:\hot-step-flash-corpus\_head_final"
if not defined MINUTES set "MINUTES=90"
set PYTHONIOENCODING=utf8
python "%~dp0train_head.py" --corpus "%CORPUS%" --out "%OUT%" --minutes %MINUTES% --epoch-steps 1000 >> "%OUT%.log" 2>&1
