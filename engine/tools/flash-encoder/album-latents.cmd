@echo off
REM Per-song latent refinement for a staged album (prepare_album.py latents); resumable: a song in
REM refine.json with its latents file is skipped. Usage: tools\detach.ps1 engine\tools\flash-encoder\album-latents.cmd
REM Override any of these in the environment first; or pass the album folder and the python.exe as the two arguments.
if not "%~1"=="" set "ALBUM=%~1"
if not "%~2"=="" set "PYTHON=%~2"
if not defined ALBUM set "ALBUM=F:\hot-step-flash-album-a"
if not defined FLASH set "FLASH=D:\Ace-Step-Latest\hotstep-1500-flash"
if not defined ENCODER set "ENCODER=%~dp0..\..\..\_experiments\flash-encoder-d0\e1.pt"
if not defined PYTHON set "PYTHON=%FLASH%\source\.venv\Scripts\python.exe"
if not defined STEPS set "STEPS=38"
if not defined LR set "LR=0.02"
if not defined CORE set "CORE=384"
set PYTHONIOENCODING=utf8
"%PYTHON%" "%~dp0prepare_album.py" latents --manifest "%ALBUM%\album.jsonl" --dir "%ALBUM%" --weights "%ENCODER%" --source "%FLASH%\source" --decoder "%FLASH%\assets\decoder" --steps %STEPS% --lr %LR% --core %CORE% >> "%ALBUM%\latents.log" 2>&1
