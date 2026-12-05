# Configure all Python, ML, Jupyter, and pip caches/temp directories inside the project folder.
$ProjectRoot = Split-Path -Parent $PSScriptRoot

$CacheDir = Join-Path $ProjectRoot ".cache"
$TempDir = Join-Path $ProjectRoot ".tmp"

$Dirs = @(
    $CacheDir,
    $TempDir,
    (Join-Path $CacheDir "pip"),
    (Join-Path $CacheDir "matplotlib"),
    (Join-Path $CacheDir "torch"),
    (Join-Path $CacheDir "torchinductor"),
    (Join-Path $CacheDir "ruff"),
    (Join-Path $CacheDir "pytest"),
    (Join-Path $CacheDir "ipython"),
    (Join-Path $CacheDir "jupyter\data"),
    (Join-Path $CacheDir "jupyter\config"),
    (Join-Path $TempDir "joblib"),
    (Join-Path $TempDir "jupyter")
)
foreach ($d in $Dirs) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

$env:PYTHONPATH = Join-Path $ProjectRoot "src"
$env:TMP = $TempDir
$env:TEMP = $TempDir
$env:TMPDIR = $TempDir
$env:XDG_CACHE_HOME = $CacheDir
$env:PIP_CONFIG_FILE = Join-Path $ProjectRoot ".pip\pip.ini"
$env:PIP_CACHE_DIR = Join-Path $CacheDir "pip"
$env:MPLCONFIGDIR = Join-Path $CacheDir "matplotlib"
$env:TORCH_HOME = Join-Path $CacheDir "torch"
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $CacheDir "torchinductor"
$env:JOBLIB_TEMP_FOLDER = Join-Path $TempDir "joblib"
$env:RUFF_CACHE_DIR = Join-Path $CacheDir "ruff"
$env:IPYTHONDIR = Join-Path $CacheDir "ipython"
$env:JUPYTER_DATA_DIR = Join-Path $CacheDir "jupyter\data"
$env:JUPYTER_CONFIG_DIR = Join-Path $CacheDir "jupyter\config"
$env:JUPYTER_RUNTIME_DIR = Join-Path $TempDir "jupyter"

$VenvActivate = Join-Path $ProjectRoot ".venv\Scripts\Activate.ps1"
if (Test-Path $VenvActivate) {
    & $VenvActivate
}

Write-Host "Configured project-local environment inside: $ProjectRoot"
