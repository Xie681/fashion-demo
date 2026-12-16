param(
    [ValidateSet("CUDA", "CPU", "Existing")]
    [string]$Mode = "CUDA",

    [string]$Python = "",

    [switch]$Offline
)

$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

function Invoke-Checked {
    param(
        [string]$Exe,
        [string[]]$Arguments
    )

    & $Exe @Arguments

    if ($LASTEXITCODE -ne 0) {
        throw "Command failed: $Exe $Arguments"
    }
}

Write-Host "Fashion Vision 2.0 Setup"
Write-Host "Mode: $Mode"

if ($Offline -and $Mode -ne "Existing") {
    throw "Offline mode requires an existing Python environment."
}

if ($Mode -eq "Existing") {

    if (-not $Python) {
        $Python = "python"
    }

}
else {

    $venv = Join-Path $PSScriptRoot ".venv"
    $venvPython = Join-Path $venv "Scripts\python.exe"

    if (-not (Test-Path $venvPython)) {

        if ($Python) {

            Invoke-Checked -Exe $Python -Arguments @(
                "-m", "venv", $venv
            )

        }
        else {

            Invoke-Checked -Exe "py" -Arguments @(
                "-3.12", "-m", "venv", $venv
            )
        }
    }

    $Python = $venvPython

    Invoke-Checked -Exe $Python -Arguments @(
        "-m", "pip", "install", "--upgrade", "pip"
    )

    if ($Mode -eq "CUDA") {

        $index = "https://download.pytorch.org/whl/cu128"

    }
    else {

        $index = "https://download.pytorch.org/whl/cpu"
    }

    Invoke-Checked -Exe $Python -Arguments @(
        "-m", "pip", "install",
        "torch==2.8.0",
        "torchvision==0.23.0",
        "--index-url", $index
    )

    Invoke-Checked -Exe $Python -Arguments @(
        "-m", "pip", "install",
        "-r", "requirements-v2.txt"
    )
}

Invoke-Checked -Exe $Python -Arguments @(
    "-c",
    "import sys; assert sys.version_info[:2] == (3,12); print(sys.version)"
)

Invoke-Checked -Exe $Python -Arguments @(
    "-m", "pip", "check"
)

Invoke-Checked -Exe $Python -Arguments @(
    "-c",
    "import torch, torchvision, cv2, numpy, PIL, pandas, altair, streamlit, transformers, huggingface_hub; print('Dependencies: PASSED'); print('CUDA:', torch.cuda.is_available())"
)

if ($Mode -eq "CUDA") {

    Invoke-Checked -Exe $Python -Arguments @(
        "-c",
        "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
    )
}

if ($Offline) {

    Invoke-Checked -Exe $Python -Arguments @(
        "download_models.py", "--verify-only"
    )

}
else {

    Invoke-Checked -Exe $Python -Arguments @(
        "download_models.py"
    )
}

Invoke-Checked -Exe $Python -Arguments @(
    "-m", "py_compile",
    "app_v2.py",
    "ui_v2.py",
    "pipeline_v2.py"
)

Write-Host ""
Write-Host "Setup completed successfully." -ForegroundColor Green
Write-Host "Python: $Python"
Write-Host "Start with run_v2.ps1 using this Python executable."
