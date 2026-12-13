@echo off
REM Train a Flash DiT adapter on a prepared album (ace-train flash-dit-train); the log is <run>\train.log.
REM Usage: tools\detach.ps1 engine\tools\flash-encoder\dit-train.cmd <run folder, must not exist> <rank> <lr> <steps> [album folder]
REM The album defaults to the ALBUM variable, then F:\hot-step-flash-album-a. Override FLASH in the environment.
if not defined ALBUM set "ALBUM=F:\hot-step-flash-album-a"
if not defined FLASH set "FLASH=D:\Ace-Step-Latest\hotstep-1500-flash"
set "RUN=%~1"
if not "%~5"=="" set "ALBUM=%~5"
mkdir "%RUN%.log" 2>nul
"%~dp0..\..\build\Release\ace-train.exe" flash-dit-train --dit "%FLASH%\gguf\dit.gguf" --lm "%FLASH%\gguf\lm.gguf" --corpus "%ALBUM%" --out "%RUN%" --rank %~2 --alpha %~2 --lr %~3 --steps %~4 --save-every 250 --window 768 > "%RUN%.log\train.log" 2>&1
