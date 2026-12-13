@echo off
REM Render the DiT adapter ladder (dit-ladder.py render); resumable, the log is <out>.log.txt.
REM Usage: tools\detach.ps1 engine\tools\flash-encoder\dit-ladder.cmd <run folder> <render folder> <python.exe> [flash folder]
if "%~4"=="" (set "FLASH=D:\Ace-Step-Latest\hotstep-1500-flash") else (set "FLASH=%~4")
"%~3" "%~dp0dit-ladder.py" render --run "%~1" --out "%~2" --flash "%FLASH%" >> "%~2.log.txt" 2>&1
