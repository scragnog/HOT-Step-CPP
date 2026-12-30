# LAUNCH.bat must refuse to start a second server when its port is held.
# Run: pwsh -NoProfile -File tests\launcher-port-guard.test.ps1 [-Launcher <LAUNCH.bat to test>]
#
# The launcher runs in a sandbox copy: stub server\node_modules and ui\dist, a stub npx that only
# drops a marker file, and an empty browser helper. No real server, no port 3001, no kill.
# The "held" case listens on a spare port from this very process, so the expected pid is $PID.
param([string]$Launcher = (Join-Path $PSScriptRoot '..\LAUNCH.bat'))
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Launcher = (Resolve-Path $Launcher).Path
$box = Join-Path $repo ('tools\_probe_tmp\launcher-guard-{0}' -f $PID)
$fail = 0
try {
  New-Item -ItemType Directory -Force (Join-Path $box 'server\node_modules'), (Join-Path $box 'ui\dist'), (Join-Path $box 'tools'), (Join-Path $box 'stubbin') | Out-Null
  Copy-Item $Launcher (Join-Path $box 'LAUNCH.bat')
  $guard = Join-Path $repo 'tools\port-guard.ps1'
  if (Test-Path $guard) { Copy-Item $guard (Join-Path $box 'tools\port-guard.ps1') }
  Set-Content (Join-Path $box 'open-browser-if-needed.mjs') '// stub'
  $marker = Join-Path $box 'server-started.marker'
  Set-Content (Join-Path $box 'stubbin\npx.cmd') "@echo STARTED> `"$marker`""

  function Run-Launcher([int]$port) {
    Remove-Item $marker -ErrorAction SilentlyContinue
    $env:SERVER_PORT = "$port"
    $env:PATH = (Join-Path $box 'stubbin') + ';' + $env:PATH
    $text = (& cmd.exe /d /c "`"$(Join-Path $box 'LAUNCH.bat')`" < NUL 2>&1" | Out-String)
    [pscustomobject]@{ Exit = $LASTEXITCODE; Text = $text; Started = (Test-Path $marker) }
  }

  # A free spare port: bind 0, read it, release it.
  $probe = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0); $probe.Start()
  $port = $probe.LocalEndpoint.Port; $probe.Stop()

  # Case 1: the port is held by this process.
  $stub = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $port); $stub.Start()
  try { $held = Run-Launcher $port } finally { $stub.Stop() }
  "held port $port : exit=$($held.Exit) started=$($held.Started)"
  ($held.Text -split "`r?`n" | Where-Object { $_ -match 'REFUSED|Starting server' } | ForEach-Object { "  | $_" })
  if ($held.Exit -eq 0) { "FAIL: launcher exited 0 on a held port"; $fail++ }
  if ($held.Started) { "FAIL: launcher started a server on a held port"; $fail++ }
  if ($held.Text -notmatch "pid $PID\b") { "FAIL: message does not name pid $PID"; $fail++ }
  if ($held.Text -notmatch 'started \d{4}-\d\d-\d\d \d\d:\d\d:\d\d') { "FAIL: message has no start time"; $fail++ }

  # Both wrappers must also see the moved data folder's .env without SERVER_PORT.
  Remove-Item Env:SERVER_PORT -ErrorAction SilentlyContinue
  $env:HOT_STEP_DATA_ROOT = $box
  New-Item -ItemType Directory (Join-Path $box 'settings') | Out-Null
  Set-Content (Join-Path $box 'settings\.env') ('SERVER_PORT="{0}" # custom port' -f $port)
  $stub = [Net.Sockets.TcpListener]::new([Net.IPAddress]::IPv6Loopback, $port)
  $stub.Start()
  try {
    foreach ($script in 'dev.bat', 'LAUNCH.bat') {
      $fake = Join-Path $box $script
      Set-Content $fake '@exit /b 1'
      $result = & pwsh -NoProfile -File (Join-Path $repo 'tools\detach.ps1') $fake
      if ($LASTEXITCODE -ne 2 -or "$result" -notmatch "port $port .*pid $PID\b") {
        "FAIL: detach did not refuse $script on the configured IPv6 port ($result)"; $fail++
      }
    }
  } finally { $stub.Stop() }
  Copy-Item $Launcher (Join-Path $box 'LAUNCH.bat') -Force

  # Case 2: the port is free.
  $free = Run-Launcher $port
  "free port $port : exit=$($free.Exit) started=$($free.Started)"
  if ($free.Exit -ne 0) { "FAIL: launcher exited $($free.Exit) on a free port"; $fail++ }
  if (-not $free.Started) { "FAIL: launcher did not start the server on a free port"; $fail++ }
} finally {
  if (Test-Path $box) { Remove-Item $box -Recurse -Force }
}
if ($fail) { "$fail check(s) failed"; exit 1 } else { 'launcher port guard: ok' }
