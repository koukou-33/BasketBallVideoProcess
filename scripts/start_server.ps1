<#
.SYNOPSIS
    Starts the BasketballVideoMaker FastAPI LAN AI Server on 0.0.0.0:8000.

.DESCRIPTION
    Displays local Wi-Fi / LAN IPv4 addresses and mobile web preview URLs,
    then launches uvicorn using the project's Conda Python environment.
#>

param(
    [string]$HostAddress = "0.0.0.0",
    [int]$Port = 8000,
    [string]$EnvName = "basketball",
    [string]$PythonExe = "",
    [switch]$Reload
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$SrcDir = Join-Path $RepoRoot "src"

if (-not $PythonExe) {
    $Candidates = @()
    if ($env:CONDA_PREFIX) {
        $Candidates += (Join-Path $env:CONDA_PREFIX "python.exe")
    }
    if ($env:USERPROFILE) {
        $Candidates += (Join-Path $env:USERPROFILE ".conda\envs\$EnvName\python.exe")
        $Candidates += (Join-Path $env:USERPROFILE "miniconda3\envs\$EnvName\python.exe")
        $Candidates += (Join-Path $env:USERPROFILE "anaconda3\envs\$EnvName\python.exe")
    }
    $Candidates += "C:\ProgramData\miniconda3\envs\$EnvName\python.exe"
    $Candidates += "C:\ProgramData\anaconda3\envs\$EnvName\python.exe"

    foreach ($cand in $Candidates) {
        if (Test-Path $cand) {
            $PythonExe = $cand
            break
        }
    }
}

if (-not $PythonExe) {
    $PyCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($PyCmd) {
        $PythonExe = $PyCmd.Source
    }
}

if (-not $PythonExe -or -not (Test-Path $PythonExe)) {
    Write-Error "Python environment '$EnvName' not found. Run .\scripts\setup_env.ps1 first or pass -PythonExe <path>."
    exit 1
}

# Ensure basketball_maker package is importable regardless of working directory
if ($env:PYTHONPATH) {
    $env:PYTHONPATH = "$SrcDir;$env:PYTHONPATH"
} else {
    $env:PYTHONPATH = $SrcDir
}

# Discover local Wi-Fi / LAN IPv4 addresses
$LanIps = @()
try {
    $LanIps = @(
        Get-NetIPAddress -AddressFamily IPv4 -ErrorAction Stop |
        Where-Object {
            $_.IPAddress -notlike "127.*" -and
            $_.IPAddress -notlike "169.254.*" -and
            $_.AddressState -eq "Preferred"
        } |
        Select-Object -ExpandProperty IPAddress -Unique
    )
} catch {
    $LanIps = @(
        [System.Net.Dns]::GetHostAddresses([System.Net.Dns]::GetHostName()) |
        Where-Object {
            $_.AddressFamily -eq [System.Net.Sockets.AddressFamily]::InterNetwork -and
            $_.IPAddressToString -notlike "127.*" -and
            $_.IPAddressToString -notlike "169.254.*"
        } |
        ForEach-Object { $_.IPAddressToString } |
        Select-Object -Unique
    )
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  BasketballVideoMaker LAN AI Server (RTX 3060 Kernel)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Workspace : $RepoRoot" -ForegroundColor Gray
Write-Host "  Python    : $PythonExe" -ForegroundColor Gray
Write-Host "  Bind      : http://${HostAddress}:${Port}" -ForegroundColor Gray
Write-Host ""
Write-Host "  Local Preview : http://127.0.0.1:${Port}/preview" -ForegroundColor Green
Write-Host "  API Health    : http://127.0.0.1:${Port}/api/health" -ForegroundColor Green
Write-Host "  OpenAPI Docs  : http://127.0.0.1:${Port}/docs" -ForegroundColor Green

if ($LanIps.Count -gt 0) {
    Write-Host ""
    Write-Host "  Mobile / Same Wi-Fi LAN URLs:" -ForegroundColor Yellow
    foreach ($ip in $LanIps) {
        Write-Host "    Preview : http://${ip}:${Port}/preview" -ForegroundColor White
        Write-Host "    API     : http://${ip}:${Port}/api/health" -ForegroundColor DarkGray
    }
} else {
    Write-Host ""
    Write-Host "  [!] No active LAN IPv4 address detected; check Wi-Fi/Ethernet." -ForegroundColor Yellow
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

Set-Location $RepoRoot
$UvicornArgs = @(
    "-m", "uvicorn",
    "basketball_maker.server:app",
    "--host", $HostAddress,
    "--port", "$Port"
)
if ($Reload) {
    $UvicornArgs += "--reload"
}

& $PythonExe @UvicornArgs
exit $LASTEXITCODE
