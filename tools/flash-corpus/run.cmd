@echo off
REM Render (or resume) the Flash training corpus. Songs already in manifest.jsonl are skipped.
REM   start/resume:  pwsh -NoProfile -File tools\detach.ps1 tools\flash-corpus\run.cmd
REM   stop cleanly:  type nul > F:\hot-step-flash-corpus\STOP   (ends after the current song)
REM   resume after a stop: del F:\hot-step-flash-corpus\STOP, then start again
REM   more songs:    node tools\flash-corpus\make-prompts.mjs 6000 F:\hot-step-flash-corpus\prompts.jsonl
REM                  (the first N ids stay the same), then start again
REM Override with FLASH_GGUF (model folder) and CORPUS (output folder).
if not defined FLASH_GGUF set "FLASH_GGUF=D:\Ace-Step-Latest\hotstep-1500-flash\gguf"
if not defined CORPUS set "CORPUS=F:\hot-step-flash-corpus"
"%~dp0..\..\engine\build\Release\flash-corpus.exe" --lm "%FLASH_GGUF%\lm.gguf" --dit "%FLASH_GGUF%\dit.gguf" --decoder "%FLASH_GGUF%\decoder.gguf" --prompts "%CORPUS%\prompts.jsonl" --out "%CORPUS%" >> "%CORPUS%\run.log" 2>&1
