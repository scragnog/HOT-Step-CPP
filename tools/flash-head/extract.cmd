@echo off
REM Refresh the MERT feature cache for every finished corpus song (cached songs are skipped).
REM Multi-layer: set BLOCKS=8,12,16 (Conformer blocks 0..19) and MERT=<a fresh folder>; block 20 is the
REM plain .mert.f16. A song is skipped only when MERT holds its codes and every requested block file; else it is re-dumped.
if not defined CORPUS set "CORPUS=F:\hot-step-flash-corpus"
if not defined TOK set "TOK=N:\HOT-Step Data\models\yue2\yue2-tok-f16.gguf"
if not defined MERT set "MERT=%CORPUS%\_mert"
set "DUMP=--dump-mert"
if defined BLOCKS set "DUMP=--dump-mert-blocks %BLOCKS%"
node "%~dp0make-mert-manifest.mjs" "%CORPUS%" 1000000000 "%MERT%" || exit /b 1
"%~dp0..\..\engine\build\Release\ace-train.exe" yue2-tokenize --manifest "%MERT%\yue2_preprocess.json" --tok "%TOK%" %DUMP%
