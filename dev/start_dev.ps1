param(
    [int]$Port = 8300,
    [switch]$Real,
    [switch]$Mock,
    [switch]$CleanData,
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

$UseMock = [bool]($Mock -and -not $Real)

function Find-BasePython {
    foreach ($cand in @("python", "python3")) {
        $cmd = Get-Command $cand -ErrorAction SilentlyContinue
        if ($cmd) { return @($cmd.Source) }
    }
    $pyLauncher = Get-Command "py" -ErrorAction SilentlyContinue
    if ($pyLauncher) { return @($pyLauncher.Source, "-3") }
    throw "Python 3.10+ not found in PATH. Please install Python 3 or pass -Python <path>."
}

function Test-DevPython {
    param([string]$PyExe)
    if (!$PyExe -or !(Test-Path $PyExe)) { return $false }
    & $PyExe -c "import aiohttp, comfyui_frontend_package, jinja2, numpy, PIL" 2>$null
    return ($LASTEXITCODE -eq 0)
}

function Find-ComfyRuntime {
    param([string]$ExplicitRoot)
    $roots = New-Object System.Collections.Generic.List[string]
    if ($ExplicitRoot) { $roots.Add($ExplicitRoot) }
    if ($env:XCN_COMFY_ROOT) { $roots.Add($env:XCN_COMFY_ROOT) }
    if ((Split-Path -Leaf (Split-Path -Parent $RepoRoot)) -ieq "custom_nodes") {
        $roots.Add((Split-Path -Parent (Split-Path -Parent $RepoRoot)))
    }
    foreach ($drive in (Get-PSDrive -PSProvider FileSystem)) {
        $r = $drive.Root
        foreach ($sub in @("ComfyUI", "SDComfyUI", "ComfyUI_windows_portable", "ComfyUI_windows_portable\ComfyUI")) {
            $cand = Join-Path $r $sub
            if (Test-Path $cand) { $roots.Add($cand) }
        }
    }
    $homeComfy = Join-Path $HOME "ComfyUI"
    if (Test-Path $homeComfy) { $roots.Add($homeComfy) }

    $seen = @{}
    foreach ($root in $roots) {
        if (!$root -or !(Test-Path $root)) { continue }
        $normRoot = (Resolve-Path $root).Path
        if ($seen.ContainsKey($normRoot.ToLowerInvariant())) { continue }
        $seen[$normRoot.ToLowerInvariant()] = $true

        $pyCandidates = @(
            (Join-Path $normRoot "venv\Scripts\python.exe"),
            (Join-Path $normRoot "python_embeded\python.exe"),
            (Join-Path (Split-Path -Parent $normRoot) "python_embeded\python.exe")
        )
        foreach ($pyCand in $pyCandidates) {
            if (Test-Path $pyCand) {
                if (Test-DevPython -PyExe $pyCand) {
                    $detectedRoot = $normRoot
                    if (!(Test-Path (Join-Path $detectedRoot "comfy")) -and (Test-Path (Join-Path $detectedRoot "ComfyUI\comfy"))) {
                        $detectedRoot = Join-Path $detectedRoot "ComfyUI"
                    }
                    return @{ Python = $pyCand; ComfyRoot = $detectedRoot }
                }
            }
        }
    }
    return $null
}

$Py = $Python
if (!$Py -and !$UseMock -and $env:XCN_PYTHON) { $Py = $env:XCN_PYTHON }
if (!$Py -and !$UseMock -and $env:COMFYUI_PYTHON) { $Py = $env:COMFYUI_PYTHON }

if (!$Py -and !$UseMock) {
    $comfyInfo = Find-ComfyRuntime -ExplicitRoot $ComfyRoot
    if ($comfyInfo) {
        $Py = $comfyInfo.Python
        if (!$ComfyRoot -and $comfyInfo.ComfyRoot) {
            $ComfyRoot = $comfyInfo.ComfyRoot
        }
        Write-Host "[XCN Dev] Auto-detected ComfyUI runtime: $Py (ComfyRoot: $ComfyRoot)" -ForegroundColor Green
    } else {
        Write-Host "[XCN Dev] No ComfyUI Python with CUDA/llama_cpp auto-detected; falling back to dev\.venv (pass -Python <ComfyUI-python> for local GPU models)." -ForegroundColor Yellow
    }
}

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
if (!(Test-DevPython -PyExe $Py)) {
    throw "Selected Python ($Py) is missing required dev dependencies (aiohttp, comfyui_frontend_package, jinja2, numpy, PIL)."
}

$cmdArgs = @("$PSScriptRoot\dev_server.py", "--port", "$Port")
if ($UseMock) { $cmdArgs += "--mock" }
if ($CleanData) { $cmdArgs += "--clean-data" }
if ($UseProdData) { $cmdArgs += "--use-prod-data" }
if ($ComfyRoot) { $cmdArgs += @("--comfy-root", $ComfyRoot) }
if (!$NoOpen) { $cmdArgs += "--open" }

$modeLabel = if ($UseMock) { "MOCK" } else { "REAL" }
Write-Host "[XCN Every Prompt] Launching ComfyUI Dev HMR Server [$modeLabel] on http://127.0.0.1:$Port (Python: $Py) ..." -ForegroundColor Cyan
& $Py @cmdArgs
