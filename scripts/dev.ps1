<#
.SYNOPSIS
    Starts Tab Studio local development servers (FastAPI + Vite).

.DESCRIPTION
    Prepends .tools/ffmpeg/bin to PATH if present, then launches:
      - FastAPI backend on http://127.0.0.1:8000 (using apps/api/.venv)
      - Vite frontend on http://127.0.0.1:5173 (using apps/web)
    Press Ctrl+C to cleanly stop both servers.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\dev.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\dev.ps1 -ApiOnly
#>

[CmdletBinding()]
param(
    [string]$ApiHost = "127.0.0.1",
    [int]$ApiPort = 8000,
    [string]$WebHost = "127.0.0.1",
    [int]$WebPort = 5173,
    [switch]$ApiOnly,
    [switch]$WebOnly,
    [switch]$NoReload
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ($ApiOnly -and $WebOnly) {
    throw "Cannot specify both -ApiOnly and -WebOnly."
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ApiDir = Join-Path $RepoRoot "apps\api"
$WebDir = Join-Path $RepoRoot "apps\web"
$VenvPython = Join-Path $ApiDir ".venv\Scripts\python.exe"
$FfmpegBin = Join-Path $RepoRoot ".tools\ffmpeg\bin"

# Prepend local portable ffmpeg to PATH if present
if (Test-Path $FfmpegBin) {
    $env:PATH = "$FfmpegBin;$env:PATH"
    Write-Host "Added portable ffmpeg to PATH: $FfmpegBin" -ForegroundColor DarkGray
}

$runApi = -not $WebOnly
$runWeb = -not $ApiOnly

if ($runApi -and -not (Test-Path $VenvPython)) {
    throw "Backend venv not found at $VenvPython. Run .\scripts\setup.ps1 first."
}

$NpmExe = $null
if ($runWeb) {
    if (-not (Test-Path (Join-Path $WebDir "package.json"))) {
        throw "Frontend package.json not found in $WebDir."
    }
    if (-not (Test-Path (Join-Path $WebDir "node_modules"))) {
        throw "Frontend dependencies not installed in $WebDir\node_modules. Run .\scripts\setup.ps1 first."
    }
    $npmCmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
    if (-not $npmCmd) {
        $npmCmd = Get-Command npm -ErrorAction SilentlyContinue
    }
    if (-not $npmCmd) {
        throw "npm not found on PATH. Install Node.js 20+."
    }
    $NpmExe = $npmCmd.Source
}

$uvicornArgs = @("-m", "uvicorn", "app.main:app", "--host", $ApiHost, "--port", "$ApiPort")
if (-not $NoReload) {
    $uvicornArgs += "--reload"
}

$viteArgs = @("run", "dev", "--", "--host", $WebHost, "--port", "$WebPort")

function Stop-ChildTree {
    param([System.Diagnostics.Process]$Proc)
    if ($null -eq $Proc) {
        return
    }
    try {
        if (-not $Proc.HasExited) {
            & taskkill /PID $Proc.Id /T /F 2>$null | Out-Null
        }
    } catch {
        try {
            Stop-Process -Id $Proc.Id -Force -ErrorAction SilentlyContinue
        } catch {
            # Ignore already exited process
        }
    }
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Tab Studio Local Development Server" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
if ($runWeb) {
    Write-Host "  Web UI   : http://$WebHost`:$WebPort" -ForegroundColor Green
}
if ($runApi) {
    Write-Host "  API      : http://$ApiHost`:$ApiPort" -ForegroundColor Green
    Write-Host "  API Docs : http://$ApiHost`:$ApiPort/docs" -ForegroundColor DarkCyan
}
Write-Host "  Press Ctrl+C to stop." -ForegroundColor DarkGray
Write-Host ""

# Single-service foreground mode
if ($ApiOnly) {
    Push-Location $ApiDir
    try {
        & $VenvPython @uvicornArgs
    } finally {
        Pop-Location
    }
    exit $LASTEXITCODE
}

if ($WebOnly) {
    Push-Location $WebDir
    try {
        & $NpmExe @viteArgs
    } finally {
        Pop-Location
    }
    exit $LASTEXITCODE
}

# Dual-service mode
$apiProc = $null
$webProc = $null

try {
    $apiProc = Start-Process -FilePath $VenvPython `
        -ArgumentList $uvicornArgs `
        -WorkingDirectory $ApiDir `
        -NoNewWindow `
        -PassThru

    $webProc = Start-Process -FilePath $NpmExe `
        -ArgumentList $viteArgs `
        -WorkingDirectory $WebDir `
        -NoNewWindow `
        -PassThru

    while (-not $apiProc.HasExited -and -not $webProc.HasExited) {
        Start-Sleep -Milliseconds 400
    }

    if ($apiProc.HasExited) {
        Write-Host "Backend API exited with code $($apiProc.ExitCode)." -ForegroundColor Yellow
    }
    if ($webProc.HasExited) {
        Write-Host "Frontend Vite exited with code $($webProc.ExitCode)." -ForegroundColor Yellow
    }
} finally {
    Write-Host ""
    Write-Host "Shutting down Tab Studio servers..." -ForegroundColor Yellow
    Stop-ChildTree -Proc $apiProc
    Stop-ChildTree -Proc $webProc
}
