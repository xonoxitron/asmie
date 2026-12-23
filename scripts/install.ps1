<#
.SYNOPSIS
    ASMIE (Assembly Inference Engine) - Zero-Stress Windows PowerShell Installer.

.DESCRIPTION
    Auto-detects CMake, Ninja, MinGW-w64 (Win64 hand-written x86_64 assembly!),
    Clang, or Visual Studio MSVC, builds libasmie + asmie.dll + asmie-cli.exe,
    runs CTest verification, and installs cleanly into -Prefix.

    Works BOTH inside a local repository checkout AND piped via irm | iex.

.EXAMPLE
    irm https://raw.githubusercontent.com/xonoxitron/asmie/main/scripts/install.ps1 | iex
    .\scripts\install.ps1
    .\scripts\install.ps1 -Prefix "$env:LOCALAPPDATA\asmie" -Toolchain mingw
    .\scripts\install.ps1 -Toolchain msvc -NoAsm
    .\scripts\install.ps1 -Uninstall
#>

[CmdletBinding()]
param(
    [string]$Prefix = (Join-Path $env:LOCALAPPDATA "asmie"),
    [ValidateSet("auto", "mingw", "clang", "msvc")]
    [string]$Toolchain = "auto",
    [ValidateSet("Release", "Debug", "RelWithDebInfo")]
    [string]$BuildType = "Release",
    [string]$RepoUrl = "https://github.com/xonoxitron/asmie.git",
    [string]$Ref = "main",
    [switch]$NoAsm,
    [switch]$SkipTests,
    [switch]$Uninstall,
    [switch]$Help
)

$ErrorActionPreference = "Stop"

function Write-Info([string]$Message) {
    Write-Host "[ASMIE] $Message" -ForegroundColor Cyan
}

function Write-Warn([string]$Message) {
    Write-Host "[ASMIE][WARN] $Message" -ForegroundColor Yellow
}

if ($Help) {
    if ($MyInvocation.MyCommand.Path) {
        Get-Help $MyInvocation.MyCommand.Path -Detailed
    } else {
        Write-Host "ASMIE Windows Installer: irm https://raw.githubusercontent.com/xonoxitron/asmie/main/scripts/install.ps1 | iex"
    }
    exit 0
}

if ($Uninstall) {
    Write-Info "Removing ASMIE installation from $Prefix ..."
    $Targets = @(
        (Join-Path $Prefix "bin\asmie-cli.exe"),
        (Join-Path $Prefix "bin\asmie.dll"),
        (Join-Path $Prefix "bin\libasmie.dll"),
        (Join-Path $Prefix "lib\asmie.lib"),
        (Join-Path $Prefix "lib\libasmie.a"),
        (Join-Path $Prefix "lib\libasmie.dll.a"),
        (Join-Path $Prefix "lib\pkgconfig\asmie.pc")
    )
    foreach ($t in $Targets) {
        if (Test-Path $t) { Remove-Item -Force $t }
    }
    $IncDir = Join-Path $Prefix "include\asmie"
    if (Test-Path $IncDir) { Remove-Item -Recurse -Force $IncDir }
    Write-Info "Uninstall complete."
    exit 0
}

# Locate local repository checkout, or shallow-clone into a temporary folder for `irm | iex`
$RepoRoot = ""
$TempCloneDir = ""

if ($MyInvocation.MyCommand.Path) {
    $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    $CandRoot  = (Resolve-Path (Join-Path $ScriptDir "..")).Path
    if ((Test-Path (Join-Path $CandRoot "CMakeLists.txt")) -and
        (Test-Path (Join-Path $CandRoot "include\asmie\asmie.h"))) {
        $RepoRoot = $CandRoot
    }
}

if (-not $RepoRoot -and
    (Test-Path (Join-Path (Get-Location) "CMakeLists.txt")) -and
    (Test-Path (Join-Path (Get-Location) "include\asmie\asmie.h"))) {
    $RepoRoot = (Get-Location).Path
}

try {
    if (-not $RepoRoot) {
        $GitCmd = Get-Command git -ErrorAction SilentlyContinue
        if (-not $GitCmd) {
            throw "git not found in PATH. Install Git or clone https://github.com/xonoxitron/asmie.git manually."
        }
        $TempCloneDir = Join-Path ([System.IO.Path]::GetTempPath()) ("asmie-install-" + [System.Guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Force -Path $TempCloneDir | Out-Null
        $RepoRoot = Join-Path $TempCloneDir "asmie"
        Write-Info "Fetching ASMIE ($Ref) from $RepoUrl ..."
        & git clone --depth 1 --branch $Ref $RepoUrl $RepoRoot
        if ($LASTEXITCODE -ne 0) { throw "git clone failed." }
    }

    # 1. Verify CMake is available
    $CmakeCmd = Get-Command cmake -ErrorAction SilentlyContinue
    if (-not $CmakeCmd) {
        throw "CMake not found in PATH. Install CMake (winget install Kitware.CMake) and re-run."
    }

    $NinjaCmd = Get-Command ninja -ErrorAction SilentlyContinue
    $GccCmd   = Get-Command gcc -ErrorAction SilentlyContinue
    $ClangCmd = Get-Command clang -ErrorAction SilentlyContinue
    $ClCmd    = Get-Command cl -ErrorAction SilentlyContinue

    # 2. Auto-select best toolchain (MinGW-w64 / Clang enable full Win64 AVX2/SSE2 assembly!)
    if ($Toolchain -eq "auto") {
        if ($GccCmd) {
            $Toolchain = "mingw"
        } elseif ($ClangCmd) {
            $Toolchain = "clang"
        } else {
            $Toolchain = "msvc"
        }
    }

    $BuildDir = Join-Path $RepoRoot "build\win-$Toolchain"
    $UseAsm   = if ($NoAsm) { "OFF" } elseif ($Toolchain -eq "msvc") { "OFF" } else { "ON" }

    $CmakeArgs = @(
        "-S", $RepoRoot,
        "-B", $BuildDir,
        "-DCMAKE_INSTALL_PREFIX=$Prefix",
        "-DASMIE_USE_ASM=$UseAsm",
        "-DASMIE_BUILD_SHARED=ON",
        "-DASMIE_BUILD_CLI=ON",
        "-DASMIE_BUILD_TESTS=ON"
    )

    if ($Toolchain -eq "mingw") {
        if (-not $GccCmd) {
            throw "MinGW-w64 gcc not found. Install via MSYS2 or 'winget install BrechtSanders.WinLibs.POSIX.UCRT'."
        }
        if ($NinjaCmd) {
            $CmakeArgs += @("-G", "Ninja")
        } else {
            $CmakeArgs += @("-G", "MinGW Makefiles")
        }
        $CmakeArgs += @(
            "-DCMAKE_BUILD_TYPE=$BuildType",
            "-DCMAKE_C_COMPILER=gcc"
        )
    } elseif ($Toolchain -eq "clang") {
        if (-not $ClangCmd) {
            throw "Clang not found. Install via 'winget install LLVM.LLVM'."
        }
        if ($NinjaCmd) {
            $CmakeArgs += @("-G", "Ninja")
        }
        $CmakeArgs += @(
            "-DCMAKE_BUILD_TYPE=$BuildType",
            "-DCMAKE_C_COMPILER=clang"
        )
    } else {
        if ($UseAsm -eq "OFF" -and -not $NoAsm) {
            Write-Warn "MSVC does not assemble GNU .S files; building portable ISO C99 mode. Use -Toolchain mingw for Win64 AVX2/SSE2 assembly!"
        }
        if (-not $ClCmd) {
            Write-Info "Using default Visual Studio CMake generator..."
        }
    }

    Write-Info "Toolchain : $Toolchain (ASMIE_USE_ASM=$UseAsm, BuildType=$BuildType)"
    Write-Info "Build Dir : $BuildDir"
    Write-Info "Prefix    : $Prefix"

    # 3. Configure
    Write-Info "Configuring with CMake..."
    & cmake @CmakeArgs
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed." }

    # 4. Build
    Write-Info "Building ASMIE..."
    $BuildArgs = @("--build", $BuildDir, "--parallel")
    if ($Toolchain -eq "msvc") {
        $BuildArgs += @("--config", $BuildType)
    }
    & cmake @BuildArgs
    if ($LASTEXITCODE -ne 0) { throw "ASMIE build failed." }

    # 5. Self-Check Tests
    if (-not $SkipTests) {
        Write-Info "Running CTest verification suite..."
        $TestArgs = @("--test-dir", $BuildDir, "--output-on-failure")
        if ($Toolchain -eq "msvc") {
            $TestArgs += @("-C", $BuildType)
        }
        & ctest @TestArgs
        if ($LASTEXITCODE -ne 0) { throw "ASMIE test suite failed." }
    }

    # 6. Install
    Write-Info "Installing ASMIE into $Prefix ..."
    $InstallArgs = @("--install", $BuildDir)
    if ($Toolchain -eq "msvc") {
        $InstallArgs += @("--config", $BuildType)
    }
    & cmake @InstallArgs
    if ($LASTEXITCODE -ne 0) { throw "ASMIE install failed." }

    $InstalledDll = if (Test-Path (Join-Path $Prefix "bin\libasmie.dll")) {
        Join-Path $Prefix "bin\libasmie.dll"
    } else {
        Join-Path $Prefix "bin\asmie.dll"
    }

    Write-Info "ASMIE installed successfully!"
    Write-Host ""
    Write-Host "  CLI executable : $(Join-Path $Prefix 'bin\asmie-cli.exe')"
    Write-Host "  Headers        : $(Join-Path $Prefix 'include\asmie\asmie.h')"
    Write-Host "  Libraries      : $(Join-Path $Prefix 'lib')"
    Write-Host ""
    Write-Host "  Add to current PowerShell session:"
    Write-Host "    `$env:Path = `"$(Join-Path $Prefix 'bin');`$env:Path`""
    Write-Host "    asmie-cli --info"
    Write-Host ""
    Write-Host "  Python zero-pip binding:"
    Write-Host "    `$env:ASMIE_LIB_PATH = `"$InstalledDll`""
    Write-Host "    python bindings\python\asmie.py --info"
} finally {
    if ($TempCloneDir -and (Test-Path $TempCloneDir)) {
        Remove-Item -Recurse -Force $TempCloneDir -ErrorAction SilentlyContinue
    }
}
