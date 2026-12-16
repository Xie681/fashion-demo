param(
    [string]$Python = "",
    [int]$Port = 8502,
    [switch]$LAN
)

$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

if (-not $Python) {

    $localPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

    if (Test-Path $localPython) {
        $Python = $localPython
    }
    else {
        $Python = "python"
    }
}

& $Python -c "import torch, streamlit, transformers; print('CUDA:', torch.cuda.is_available())"

if ($LASTEXITCODE -ne 0) {
    throw "Python environment check failed."
}

$address = "127.0.0.1"

if ($LAN) {
    $address = "0.0.0.0"
}

Write-Host "Starting Fashion Vision 2.0"
Write-Host "URL: http://127.0.0.1:$Port"

& $Python -m streamlit run app_v2.py `
    --server.address $address `
    --server.port $Port

exit $LASTEXITCODE
