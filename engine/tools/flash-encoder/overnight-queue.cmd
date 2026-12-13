@echo off
REM Unattended Flash DiT album queue. Usage: tools\detach.ps1 engine	oolslash-encoder\overnight-queue.cmd <config.json>
node "%~dp0overnight-queue.mjs" %1
