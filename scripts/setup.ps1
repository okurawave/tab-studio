<#
.SYNOPSIS
    Idempotent one-command Windows setup for Tab Studio.

.DESCRIPTION
    Sets up:
      1. Python 3.11 virtual environment in apps/api/.venv via uv
      2. Backend API dependencies + optional CUDA PyTorch & ML audio stack (RTX 3060 Ti / CUDA 12.4)
      3. Portable ffmpeg + ffprobe in .tools/ffmpeg/bin (when not already on PATH)
      4. Frontend dependencies in apps/web via npm
      5. Local runtime directories (data/, models/cache/, models/custom/)

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -CpuOnly
#>

[CmdletBinding()]
param(
    [switch]$SkipMl,
    [switch]$CpuOnly,
    [switch]$SkipWeb,
    [switch]$SkipFfmpeg,
    [string]$PythonVersion = "3.11",
    [string]$CudaIndexUrl = "https://download.pytorch.org/whl/cu124"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
} catch {
    # Ignore on newer PowerShell / .NET runtimes where TLS 1.2+ is already default
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ApiDir = Join-Path $RepoRoot "apps\api"
$WebDir = Join-Path $RepoRoot "apps\web"
$VenvDir = Join-Path $ApiDir ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$ToolsFfmpegBin = Join-Path $RepoRoot ".tools\ffmpeg\bin"

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Write-Warn {
    param([string]$Message)
    Write-Host "[WARN] $Message" -ForegroundColor Yellow
}

function Resolve-UvPath {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $localUv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (Test-Path $localUv) {
        return $localUv
    }
    $cargoUv = Join-Path $env:USERPROFILE ".cargo\bin\uv.exe"
    if (Test-Path $cargoUv) {
        return $cargoUv
    }
    return $null
}

function Ensure-Directory {
    param([string]$Path)
    if (-not (Test-Path $Path)) {
        New-Item -ItemType Directory -Path $Path -Force | Out-Null
    }
}

Write-Host "Tab Studio Windows Setup" -ForegroundColor Green
Write-Host "Repository: $RepoRoot"

# 1. Runtime directories
Write-Step "Ensuring local data and model directories"
Ensure-Directory (Join-Path $RepoRoot "data\projects")
Ensure-Directory (Join-Path $RepoRoot "data\training_corpus")
Ensure-Directory (Join-Path $RepoRoot "models\cache")
Ensure-Directory (Join-Path $RepoRoot "models\custom")

# 2. Ensure uv
Write-Step "Checking uv package manager"
$UvExe = Resolve-UvPath
if (-not $UvExe) {
    Write-Host "uv not found. Installing uv via official installer..."
    Invoke-RestMethod -Uri "https://astral.sh/uv/install.ps1" | Invoke-Expression
    $UvExe = Resolve-UvPath
    if (-not $UvExe) {
        throw "Failed to locate uv after installation. Please install uv from https://docs.astral.sh/uv/ and re-run."
    }
}
Write-Host "Using uv: $UvExe"

# 3. Create Python 3.11 venv
Write-Step "Setting up Python $PythonVersion virtual environment in apps/api/.venv"
if (-not (Test-Path $VenvPython)) {
    & $UvExe venv $VenvDir --python $PythonVersion
    if ($LASTEXITCODE -ne 0) {
        throw "uv venv failed with exit code $LASTEXITCODE"
    }
} else {
    Write-Host "Existing virtual environment found: $VenvPython"
}

$pyVer = & $VenvPython --version
Write-Host "Active venv Python: $pyVer"

# 4. Install core + dev backend packages
Write-Step "Installing backend core and dev dependencies"
& $UvExe pip install --python $VenvPython -e "${ApiDir}[dev]"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install backend core/dev dependencies (exit code $LASTEXITCODE)"
}

# 5. Install ML & CUDA stack
if (-not $SkipMl) {
    Write-Step "Installing PyTorch + audio ML dependencies"
    $hasNvidiaGpu = $false
    if (-not $CpuOnly) {
        $nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if ($nvidiaSmi) {
            & $nvidiaSmi.Source --query-gpu=name --format=csv,noheader | Out-Null
            if ($LASTEXITCODE -eq 0) {
                $hasNvidiaGpu = $true
            }
        }
    }

    if ($hasNvidiaGpu) {
        Write-Host "NVIDIA GPU detected. Installing CUDA PyTorch from $CudaIndexUrl ..."
        & $UvExe pip install --python $VenvPython torch torchaudio --index-url $CudaIndexUrl
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to install CUDA PyTorch (exit code $LASTEXITCODE)"
        }
    } else {
        Write-Host "Installing CPU PyTorch (no NVIDIA GPU detected or -CpuOnly specified)..."
        & $UvExe pip install --python $VenvPython torch torchaudio
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to install CPU PyTorch (exit code $LASTEXITCODE)"
        }
    }

    Write-Host "Installing demucs, librosa, onnxruntime, and neural AMT runtime dependencies..."
    & $UvExe pip install --python $VenvPython demucs librosa onnxruntime "transformers>=4.38,<4.50" mido pretty-midi mir-eval resampy absl-py
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install ML extras (exit code $LASTEXITCODE)"
    }

    Write-Host "Installing neural AMT backends (mt3-infer + basic-pitch without overwriting PyTorch or pulling TensorFlow)..."
    try {
        & $UvExe pip install --python $VenvPython --no-deps mt3-infer basic-pitch
        if ($LASTEXITCODE -ne 0) {
            Write-Warn "Optional neural AMT backend installation exited with $LASTEXITCODE; Tab Studio will fall back to GuitarDSPTranscriber."
        } else {
            Write-Host "Pre-downloading YourMT3+ checkpoint into models\cache\yourmt3 (non-fatal if offline)..."
            $prevMt3Dir = $env:MT3_CHECKPOINT_DIR
            try {
                $env:MT3_CHECKPOINT_DIR = (Join-Path $RepoRoot "models\cache")
                & $VenvPython -c "from mt3_infer import download_model; print('YourMT3+ checkpoint:', download_model('yourmt3'))"
                if ($LASTEXITCODE -ne 0) {
                    Write-Warn "YourMT3+ checkpoint download exited with $LASTEXITCODE; Basic Pitch ONNX / GuitarDSP remain available."
                }
            } finally {
                $env:MT3_CHECKPOINT_DIR = $prevMt3Dir
            }
        }
    } catch {
        Write-Warn "Optional neural AMT installation failed: $($_.Exception.Message); Tab Studio will fall back to GuitarDSPTranscriber."
    }

    Write-Host "Attempting optional beat_this installation (non-fatal if unavailable)..."
    try {
        & $UvExe pip install --python $VenvPython "https://github.com/CPJKU/beat_this/archive/main.zip"
        if ($LASTEXITCODE -ne 0) {
            Write-Warn "Optional beat_this installation exited with $LASTEXITCODE; Tab Studio will use librosa/DSP beat tracking fallback."
        }
    } catch {
        Write-Warn "Optional beat_this installation failed: $($_.Exception.Message); Tab Studio will use librosa/DSP beat tracking fallback."
    }

    Write-Step "Verifying PyTorch and CUDA availability"
    $verifyCode = "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
    & $VenvPython -c $verifyCode
    if ($LASTEXITCODE -ne 0) {
        Write-Warn "PyTorch verification command exited with $LASTEXITCODE"
    }
} else {
    Write-Host "Skipping ML package installation (-SkipMl)."
}

# 6. Ensure portable ffmpeg + ffprobe
if (-not $SkipFfmpeg) {
    Write-Step "Checking ffmpeg and ffprobe"
    $localFfmpeg = Join-Path $ToolsFfmpegBin "ffmpeg.exe"
    $localFfprobe = Join-Path $ToolsFfmpegBin "ffprobe.exe"
    $pathFfmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
    $pathFfprobe = Get-Command ffprobe -ErrorAction SilentlyContinue

    if ((Test-Path $localFfmpeg) -and (Test-Path $localFfprobe)) {
        Write-Host "Portable ffmpeg already installed: $localFfmpeg"
    } elseif ($pathFfmpeg -and $pathFfprobe) {
        Write-Host "System ffmpeg detected on PATH: $($pathFfmpeg.Source)"
    } else {
        Write-Host "Downloading portable Windows ffmpeg into .tools/ffmpeg/bin ..."
        Ensure-Directory $ToolsFfmpegBin
        $tempZip = Join-Path $env:TEMP "tabstudio-ffmpeg-essentials.zip"
        $tempExtract = Join-Path $env:TEMP "tabstudio-ffmpeg-extract"

        if (Test-Path $tempExtract) {
            Remove-Item -Path $tempExtract -Recurse -Force
        }

        $ffmpegUrls = @(
            "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
            "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
        )

        $curlCmd = Get-Command curl.exe -ErrorAction SilentlyContinue
        $downloaded = $false
        foreach ($url in $ffmpegUrls) {
            Remove-Item -Path $tempZip -Force -ErrorAction SilentlyContinue
            try {
                Write-Host "Fetching $url ..."
                if ($curlCmd) {
                    & $curlCmd.Source -fL --connect-timeout 20 --max-time 180 -o $tempZip $url
                    if ($LASTEXITCODE -ne 0) {
                        throw "curl.exe exited with code $LASTEXITCODE"
                    }
                } else {
                    Invoke-WebRequest -Uri $url -OutFile $tempZip -UseBasicParsing -TimeoutSec 120
                }

                if ((Test-Path $tempZip) -and ((Get-Item $tempZip).Length -gt 1048576)) {
                    $downloaded = $true
                    break
                }
                throw "Downloaded file was missing or unexpectedly small"
            } catch {
                Write-Warn "Download failed from $url : $($_.Exception.Message)"
                Remove-Item -Path $tempZip -Force -ErrorAction SilentlyContinue
            }
        }

        if (-not $downloaded) {
            throw "Unable to download portable ffmpeg. Install manually (e.g. 'winget install Gyan.FFmpeg.Essentials') or place ffmpeg.exe and ffprobe.exe in .tools/ffmpeg/bin."
        }

        Expand-Archive -Path $tempZip -DestinationPath $tempExtract -Force
        $foundFfmpeg = Get-ChildItem -Path $tempExtract -Filter "ffmpeg.exe" -Recurse | Select-Object -First 1
        $foundFfprobe = Get-ChildItem -Path $tempExtract -Filter "ffprobe.exe" -Recurse | Select-Object -First 1

        if (-not $foundFfmpeg -or -not $foundFfprobe) {
            throw "Downloaded archive did not contain ffmpeg.exe and ffprobe.exe."
        }

        Copy-Item -Path $foundFfmpeg.FullName -Destination $localFfmpeg -Force
        Copy-Item -Path $foundFfprobe.FullName -Destination $localFfprobe -Force

        Remove-Item -Path $tempZip -Force -ErrorAction SilentlyContinue
        Remove-Item -Path $tempExtract -Recurse -Force -ErrorAction SilentlyContinue

        Write-Host "Installed portable ffmpeg: $localFfmpeg"
    }
} else {
    Write-Host "Skipping ffmpeg setup (-SkipFfmpeg)."
}

# 7. Install frontend dependencies
if (-not $SkipWeb) {
    $webPkg = Join-Path $WebDir "package.json"
    if (Test-Path $webPkg) {
        Write-Step "Installing frontend dependencies in apps/web"
        $npmCmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
        if (-not $npmCmd) {
            $npmCmd = Get-Command npm -ErrorAction SilentlyContinue
        }
        if (-not $npmCmd) {
            throw "npm not found on PATH. Install Node.js 20+ and re-run."
        }

        Push-Location $WebDir
        try {
            & $npmCmd.Source install
            if ($LASTEXITCODE -ne 0) {
                throw "npm install failed with exit code $LASTEXITCODE"
            }
        } finally {
            Pop-Location
        }
    } else {
        Write-Warn "apps/web/package.json not found; skipping npm install."
    }
} else {
    Write-Host "Skipping frontend setup (-SkipWeb)."
}

Write-Host ""
Write-Host "Setup complete!" -ForegroundColor Green
Write-Host "Start Tab Studio with: .\scripts\dev.ps1" -ForegroundColor Green
