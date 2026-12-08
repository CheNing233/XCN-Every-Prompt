param(
    [int]$Port = 8300,
    [switch]$Real,
    [switch]$UseProdData,
    [switch]$NoOpen,
    [string]$Python = "",
    [string]$ComfyRoot = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$DevVenvDir = Join-Path $PSScriptRoot ".venv"
$DevVenvPy = Join-Path $DevVenvDir "Scripts\python.exe"
$ReqFile = Join-Path $PSScriptRoot "requirements-dev.txt"
$StampFile = Join-Path $DevVenvDir ".deps.sha256"

function Find-BasePython {
    foreach ($cand in @("python", "python3")) {
        $cmd = Get-Command $cand -ErrorAction SilentlyContinue
        if ($cmd) { return @($cmd.Source) }
    }
    $pyLauncher = Get-Command "py" -ErrorAction SilentlyContinue
    if ($pyLauncher) { return @($pyLauncher.Source, "-3") }
    throw "Python 3.10+ not found in PATH. Please install Python 3 or pass -Python <path>."
}

$Py = $Python
if (!$Py -and $Real -and $env:XCN_PYTHON) { $Py = $env:XCN_PYTHON }
if (!$Py -and $Real -and $env:COMFYUI_PYTHON) { $Py = $env:COMFYUI_PYTHON }

if (!$Py) {
    if (!(Test-Path $DevVenvPy)) {
        Write-Host "[XCN Dev] Creating isolated virtual environment at dev\.venv ..." -ForegroundColor Yellow
        $base = Find-BasePython
        $baseExe = $base[0]
        $baseArgs = @()
        if ($base.Count -gt 1) { $baseArgs = $base[1..($base.Count - 1)] }
        & $baseExe @baseArgs -m venv $DevVenvDir
        if ($LASTEXITCODE -ne 0) { throw "Failed to create dev/.venv (exit $LASTEXITCODE)" }
    }

    $reqHash = (Get-FileHash -Path $ReqFile -Algorithm SHA256).Hash
    $curHash = if (Test-Path $StampFile) { (Get-Content -Path $StampFile -Raw).Trim() } else { "" }
    if ($reqHash -ne $curHash) {
        Write-Host "[XCN Dev] Installing dev sandbox dependencies into dev\.venv ..." -ForegroundColor Yellow
        & $DevVenvPy -m pip install --disable-pip-version-check -r $ReqFile
        if ($LASTEXITCODE -ne 0) { throw "Failed to install dev/requirements-dev.txt (exit $LASTEXITCODE)" }
        Set-Content -Path $StampFile -Value $reqHash -NoNewline
    }
    $Py = $DevVenvPy
}

# Pre-flight check so missing packages fail clearly before starting the supervisor loop
& $Py -c "import aiohttp, comfyui_frontend_package, jinja2, numpy, PIL" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "Selected Python ($Py) is missing required dev dependencies. Run without -Python to use auto-managed dev/.venv, or install dev/requirements-dev.txt."
}

$cmdArgs = @("$PSScriptRoot\dev_server.py", "--port", "$Port")
if ($Real) { $cmdArgs += "--real" }
if ($UseProdData) { $cmdArgs += "--use-prod-data" }
if ($ComfyRoot) { $cmdArgs += @("--comfy-root", $ComfyRoot) }
if (!$NoOpen) { $cmdArgs += "--open" }

Write-Host "[XCN Every Prompt] Launching ComfyUI Dev HMR Sandbox on http://127.0.0.1:$Port (Python: $Py) ..." -ForegroundColor Cyan
& $Py @cmdArgs
