<#
.SYNOPSIS
  Refuse to start a second HOT-Step server on a port something already holds.

.DESCRIPTION
  Exit 0 when nothing listens on the port. Exit 2 and print one line naming the
  holder's pid, name and start time when something does. Read-only: it never
  stops or touches the holder. A second server on top of a live one is the
  doubled-VRAM orphan problem.

  The port is -Port, else SERVER_PORT from the environment, else 3001 (the
  server's own default, server/src/config.ts).

.EXAMPLE
  pwsh -NoProfile -File tools\port-guard.ps1
#>
param([int]$Port = 0)
$ErrorActionPreference = 'Stop'
if ($Port -le 0) { $Port = if ($env:SERVER_PORT -match '^\d+$') { [int]$env:SERVER_PORT } else { 3001 } }

$held = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
if ($held.Count -eq 0) { exit 0 }

$owner = $held[0].OwningProcess
$proc = Get-Process -Id $owner -ErrorAction SilentlyContinue
$name = if ($proc) { $proc.ProcessName } else { 'unknown' }
$since = if ($proc) { try { $proc.StartTime.ToString('yyyy-MM-dd HH:mm:ss') } catch { 'unknown' } } else { 'unknown' }
"REFUSED: port $Port is already held by pid $owner ($name, started $since). Not starting a second server; use that one, or stop it yourself first."
exit 2
