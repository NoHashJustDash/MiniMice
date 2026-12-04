# SPDX-License-Identifier: AGPL-3.0-or-later
<#
.SYNOPSIS
Builds the release engine on Windows (Windows PowerShell 5.1): the Quad-4b net architecture with
link-time optimisation, profile-guided optimisation and constant search parameters.

.DESCRIPTION
Three steps, in one build directory:
  1. instrumented build (MINIMICE_PGO=GENERATE),
  2. training run: the bench with the given net,
  3. optimised build (MINIMICE_PGO=USE) and its bench.
The script fails if the two bench node counts differ (the optimisations must not change the
search). It prints the SHA-256 and the bench line of the result, which is copied to
<OutDir>\minimice.exe.

Compilers:
  msvc      cl.exe. The default generator is "Visual Studio 17 2022" (-A x64), which finds the
            compiler itself. Profiling runtime: pgort140.dll, next to cl.exe.
  clang-cl  clang-cl with lld-link and llvm-lib. Run the script from a Visual Studio developer
            PowerShell (the generator is Ninja, which needs the compiler environment) with the
            LLVM tools (clang-cl, lld-link, llvm-lib, llvm-profdata) on PATH.

.EXAMPLE
.\scripts\release-build.ps1 -Net <net.mmnnue> -OutDir <dir>
.\scripts\release-build.ps1 -Compiler clang-cl -Net <net.mmnnue> -OutDir <dir> -EmbedNet
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Net,      # Quad-4b net (.mmnnue) for the bench runs
    [Parameter(Mandatory = $true)][string]$OutDir,   # build tree, profile and the final engine
    [ValidateSet("msvc", "clang-cl")][string]$Compiler = "msvc",
    [string]$Generator = "",                         # default: see the description
    [switch]$EmbedNet,                               # also embed the net in the binary
    [int]$Jobs = 0                                   # parallel build jobs; 0 = CPUs minus two
)
$ErrorActionPreference = "Stop"

function Fail([string]$msg) { throw "release-build.ps1: error: $msg" }

function Invoke-Native([string]$exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { Fail "$exe failed with exit code $LASTEXITCODE" }
}

# Full path of the C++ compiler CMake chose (from CMakeFiles\<version>\CMakeCXXCompiler.cmake,
# which every generator writes).
function Get-CompilerPath {
    $files = @(Get-ChildItem -Path (Join-Path $buildDir "CMakeFiles\*\CMakeCXXCompiler.cmake"))
    if ($files.Count -eq 0) { Fail "CMakeCXXCompiler.cmake not found under $buildDir\CMakeFiles" }
    $line = Select-String -LiteralPath $files[0].FullName -Pattern '^set\(CMAKE_CXX_COMPILER "(.*)"\)$' |
        Select-Object -First 1
    if ($null -eq $line) { Fail "no CMAKE_CXX_COMPILER in $($files[0].FullName)" }
    return $line.Matches[0].Groups[1].Value
}

# Runs the bench with the net and returns the "Nodes searched" count; prints the bench lines.
function Invoke-Bench([string]$engine) {
    $output = & $engine "setoption name EvalFile value $netPath" bench
    if ($LASTEXITCODE -ne 0) { Fail "bench failed with exit code $LASTEXITCODE ($engine)" }
    $nodes = $null
    foreach ($line in $output) {
        if ($line -match '^Nodes searched: (\d+)$') { $nodes = $Matches[1] }
        if ($line -match '^(Nodes searched|Time \(ms\)|Nodes/second):') { Write-Host "  $line" }
    }
    if ($null -eq $nodes) { Fail "no 'Nodes searched' line in the bench output of $engine" }
    return $nodes
}

if (-not (Test-Path -LiteralPath $Net -PathType Leaf)) { Fail "net file not found: $Net" }
$netPath = (Resolve-Path -LiteralPath $Net).Path
$sourceDir = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$outPath = (Resolve-Path -LiteralPath $OutDir).Path
$buildDir = Join-Path $outPath "build"
$profileDir = Join-Path $outPath "pgo-profile"
if ($Jobs -lt 1) { $Jobs = [Math]::Max(1, [Environment]::ProcessorCount - 2) }
if ($Generator -eq "") {
    if ($Compiler -eq "msvc") { $Generator = "Visual Studio 17 2022" } else { $Generator = "Ninja" }
}
$multiConfig = $Generator -like "Visual Studio*"

foreach ($tool in @("cmake")) {
    if ($null -eq (Get-Command $tool -ErrorAction SilentlyContinue)) { Fail "$tool not found on PATH" }
}
if ($Compiler -eq "clang-cl") {
    foreach ($tool in @("clang-cl", "lld-link", "llvm-lib", "llvm-profdata")) {
        if ($null -eq (Get-Command $tool -ErrorAction SilentlyContinue)) { Fail "$tool not found on PATH" }
    }
}

function Invoke-Configure([string]$pgo) {
    $a = @("-S", $sourceDir, "-B", $buildDir, "-G", $Generator)
    if ($multiConfig) { $a += @("-A", "x64") } else { $a += "-DCMAKE_BUILD_TYPE=Release" }
    if ($Compiler -eq "clang-cl") {
        $a += @("-DCMAKE_C_COMPILER=clang-cl", "-DCMAKE_CXX_COMPILER=clang-cl",
            "-DCMAKE_LINKER=lld-link", "-DCMAKE_AR=llvm-lib")
    }
    $a += @("-DMINIMICE_NET_QUAD4=0", "-DMINIMICE_NET_QUAD4B=1",
        "-DMINIMICE_LTO=ON", "-DMINIMICE_CONST_PARAMS=ON",
        "-DMINIMICE_BUILD_TESTS=OFF", "-DMINIMICE_TUNING=OFF", "-DMINIMICE_SEARCH_STATS=OFF",
        "-DMINIMICE_ENABLE_CUDA=OFF",
        "-DMINIMICE_PGO=$pgo", "-DMINIMICE_PGO_DIR=$profileDir")
    if ($EmbedNet) { $a += "-DMINIMICE_EMBED_NET=$netPath" } else { $a += "-DMINIMICE_EMBED_NET=" }
    Invoke-Native "cmake" $a
}

# The instrumented build starts clean. The optimised build does not: a clean could delete the
# profile, and the build tool redoes every step whose command line changed (with cl.exe only the
# link, whose /USEPROFILE flag replaces /GENPROFILE; with clang-cl every compile).
function Invoke-Build([bool]$clean) {
    $a = @("--build", $buildDir, "--config", "Release", "--target", "minimice", "--parallel", "$Jobs")
    if ($clean) { $a += "--clean-first" }
    Invoke-Native "cmake" $a
}

function Get-EnginePath {
    if ($multiConfig) { $p = Join-Path $buildDir "Release\minimice.exe" } else { $p = Join-Path $buildDir "minimice.exe" }
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { Fail "engine not found after the build: $p" }
    return $p
}

Write-Host "== Step 1/3: instrumented build ($Compiler, $Generator) =="
if (Test-Path -LiteralPath $profileDir) { Remove-Item -LiteralPath $profileDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path $profileDir | Out-Null
Invoke-Configure "GENERATE"
Invoke-Build $true
$engine = Get-EnginePath

Write-Host "== Step 2/3: training run (bench) =="
$savedPath = $env:Path
try {
    if ($Compiler -eq "msvc") {
        # The instrumented engine loads pgort140.dll, which sits next to cl.exe, and writes its
        # .pgc counts to VCPROFILE_PATH.
        $toolDir = Split-Path -Parent (Get-CompilerPath)
        if (-not (Test-Path -LiteralPath (Join-Path $toolDir "pgort140.dll"))) { Fail "pgort140.dll not found in $toolDir" }
        $env:Path = "$toolDir;$savedPath"
        $env:VCPROFILE_PATH = $profileDir
        $generateNodes = Invoke-Bench $engine
        $pgcFiles = @(Get-ChildItem -LiteralPath $profileDir -Filter "*.pgc")
        if ($pgcFiles.Count -eq 0) { Fail "the training run wrote no .pgc files to $profileDir" }
        $pgomgr = Join-Path $toolDir "pgomgr.exe"
        if (-not (Test-Path -LiteralPath $pgomgr)) { Fail "pgomgr.exe not found in $toolDir" }
        $pgd = Join-Path $profileDir "minimice.pgd"
        foreach ($f in $pgcFiles) { Invoke-Native $pgomgr @("/merge", $f.FullName, $pgd) }
        $pgcFiles | Remove-Item -Force
    } else {
        $env:LLVM_PROFILE_FILE = Join-Path $profileDir "minimice-%p.profraw"
        $generateNodes = Invoke-Bench $engine
        $rawFiles = @(Get-ChildItem -LiteralPath $profileDir -Filter "*.profraw")
        if ($rawFiles.Count -eq 0) { Fail "the training run wrote no .profraw files to $profileDir" }
        $mergeArgs = @("merge", ("-output=" + (Join-Path $profileDir "minimice.profdata")))
        $mergeArgs += @($rawFiles | ForEach-Object { $_.FullName })
        Invoke-Native "llvm-profdata" $mergeArgs
    }
} finally {
    $env:Path = $savedPath
    Remove-Item Env:\VCPROFILE_PATH -ErrorAction SilentlyContinue
    Remove-Item Env:\LLVM_PROFILE_FILE -ErrorAction SilentlyContinue
}
Copy-Item -LiteralPath $engine -Destination (Join-Path $outPath "minimice-pgo-generate.exe") -Force

Write-Host "== Step 3/3: optimised build =="
Invoke-Configure "USE"
Invoke-Build $false
$engine = Get-EnginePath
$useNodes = Invoke-Bench $engine

Write-Host "bench nodes, instrumented build: $generateNodes"
Write-Host "bench nodes, optimised build:    $useNodes"
if ($generateNodes -ne $useNodes) { Fail "bench node counts differ" }

$final = Join-Path $outPath "minimice.exe"
Copy-Item -LiteralPath $engine -Destination $final -Force
$hash = (Get-FileHash -LiteralPath $final -Algorithm SHA256).Hash.ToLowerInvariant()
Write-Host "engine:  $final"
Write-Host "sha256:  $hash"
Write-Host "bench:   Nodes searched: $useNodes"
