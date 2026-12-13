@echo off
REM Unattended Flash DiT album queue: tools\detach.ps1 engine	oolslash-encoder\overnight-queue.cmd <config.json> (see overnight-queue.mjs).
node "%~dp0overnight-queue.mjs" %1
