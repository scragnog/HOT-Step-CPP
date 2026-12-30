<#
.SYNOPSIS
  Refuse to start a second HOT-Step server on a port something already holds.

.DESCRIPTION
  Exit 0 when nothing listens on the port. Exit 2 and print one line naming the
  holder's pid, name and start time when something does. Read-only: it never
  stops or touches the holder. A second server on top of a live one is the
  doubled-VRAM orphan problem.

  The port is -Port, else SERVER_PORT from the environment or the active .env, else 3001 (the
  server's own default, server/src/config.ts).

.EXAMPLE
  pwsh -NoProfile -File tools\port-guard.ps1
#>
param([int]$Port = 0)
$ErrorActionPreference = 'Stop'
if ($Port -le 0) {
  if ($env:SERVER_PORT -match '^\d+$') {
    $Port = [int]$env:SERVER_PORT
  } else {
    # As in dev-rebuild.bat, read the checkout's data pointer without running startup.
    Push-Location (Join-Path $PSScriptRoot '..\server')
    try {
      $value = & node --import tsx --input-type=module -e "
        import fs from 'node:fs';
        import { parse } from 'dotenv';
        import { locateData } from './src/dataroot/locate.ts';
        const file = locateData().children?.envFile;
        const env = file && fs.existsSync(file) ? parse(fs.readFileSync(file)) : {};
        console.log(parseInt(process.env.SERVER_PORT || env.SERVER_PORT || '3001', 10));"
      if ($LASTEXITCODE -ne 0) { throw 'Cannot read the configured server port.' }
      $Port = [int]$value
    } finally { Pop-Location }
  }
}
if ($Port -eq 0) { exit 0 } # Node chooses a free port.

$held = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
if ($held.Count -eq 0) { exit 0 }

$owner = $held[0].OwningProcess
$proc = Get-Process -Id $owner -ErrorAction SilentlyContinue
$name = if ($proc) { $proc.ProcessName } else { 'unknown' }
$since = if ($proc) { try { $proc.StartTime.ToString('yyyy-MM-dd HH:mm:ss') } catch { 'unknown' } } else { 'unknown' }
"REFUSED: port $Port is already held by pid $owner ($name, started $since). Not starting a second server; use that one, or stop it yourself first."
exit 2
