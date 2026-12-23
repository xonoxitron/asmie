<#
.SYNOPSIS
    ASMIE (Assembly Inference Engine) - Windows PowerShell launcher for tools/asmie_up.py.

.DESCRIPTION
    Zero-dependency wrapper invoking ASMIE's Python 3 stdlib model picker, hardware advisor,
    and launcher (doctor, catalog, recommend, pull, run, serve, wizard, --selftest).

.EXAMPLE
    .\scripts\asmie-up.ps1 doctor
    .\scripts\asmie-up.ps1 recommend --use-case agent --json
    .\scripts\asmie-up.ps1 run demo-micro --prompt "Hello ASMIE"
#>

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot  = (Resolve-Path (Join-Path $ScriptDir "..")).Path
$PyScript  = Join-Path $RepoRoot "tools\asmie_up.py"

if (-not (Test-Path $PyScript)) {
    Write-Error "ASMIE launcher script not found: $PyScript"
    exit 1
}

if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3 $PyScript @args
    exit $LASTEXITCODE
} elseif (Get-Command python3 -ErrorAction SilentlyContinue) {
    & python3 $PyScript @args
    exit $LASTEXITCODE
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    & python $PyScript @args
    exit $LASTEXITCODE
} else {
    Write-Error "Python 3 is required to run asmie-up.ps1"
    exit 1
}
