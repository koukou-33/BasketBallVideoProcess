<#
.SYNOPSIS
    One-click Windows environment setup for BasketballVideoMaker (Conda Python 3.11 + PyTorch CUDA 12.4 + FFmpeg).
#>
param(
    [string]$EnvName = "basketball",
    [switch]$CpuOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "[1/4] Checking Conda installation..." -ForegroundColor Cyan
if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    throw "Conda not found in PATH. Please install Miniconda or Anaconda first."
}

$existing = conda env list | Select-String -Pattern "^\s*$EnvName\s"
if (-not $existing) {
    Write-Host "[2/4] Creating Conda environment '$EnvName' (Python 3.11 + FFmpeg)..." -ForegroundColor Cyan
    conda create -n $EnvName python=3.11 ffmpeg -c conda-forge -y
} else {
    Write-Host "[2/4] Conda environment '$EnvName' already exists; updating packages..." -ForegroundColor Cyan
}

Write-Host "[3/4] Installing PyTorch and project dependencies..." -ForegroundColor Cyan
if ($CpuOnly) {
    conda run -n $EnvName pip install torch torchvision
} else {
    conda run -n $EnvName pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
}
conda run -n $EnvName pip install -r requirements.txt
conda run -n $EnvName pip install -e ".[dev]" --no-deps

Write-Host "[4/4] Verifying GPU / OpenCV / Ultralytics / FFmpeg..." -ForegroundColor Cyan
conda run -n $EnvName python -c "import torch, cv2, ultralytics, PIL, fastapi, pydantic; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
ffmpeg -version | Select-Object -First 1

Write-Host "Setup complete! Run: conda activate $EnvName" -ForegroundColor Green
