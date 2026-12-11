@echo off
REM Refresh the MERT feature cache for every finished corpus song (cached songs are skipped).
if not defined CORPUS set "CORPUS=F:\hot-step-flash-corpus"
if not defined TOK set "TOK=N:\HOT-Step Data\models\yue2\yue2-tok-f16.gguf"
node "%~dp0make-mert-manifest.mjs" "%CORPUS%" || exit /b 1
"%~dp0..\..\engine\build\Release\ace-train.exe" yue2-tokenize --manifest "%CORPUS%\_mert\yue2_preprocess.json" --tok "%TOK%" --dump-mert
