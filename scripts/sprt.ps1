# SPDX-License-Identifier: AGPL-3.0-or-later
<#
.SYNOPSIS
SPRT strength test of a new engine against a base engine with fastchess (Windows PowerShell 5.1).
.EXAMPLE
.\sprt.ps1 -Fastchess <path-to-fastchess> -NewEngine <new.exe> -BaseEngine <base.exe> -Book <book.pgn> -Concurrency 6
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Fastchess,
    [Parameter(Mandatory = $true)][string]$NewEngine,
    [Parameter(Mandatory = $true)][string]$BaseEngine,
    [Parameter(Mandatory = $true)][string]$Book,
    [string]$NewNet = "",
    [string]$BaseNet = "",
    [string[]]$NewOptions = @(),    # extra UCI options for the new engine, "Name=Value"
    [string[]]$BaseOptions = @(),   # extra UCI options for the base engine, "Name=Value"
    [string]$Tc = "10+0.1",
    [double]$Elo0 = 0,
    [double]$Elo1 = 5,
    [int]$Concurrency = 1,
    [int]$Rounds = 100000,          # upper limit in game pairs; the SPRT stops earlier
    [int]$HashMb = 16,
    [int]$Seed = 20261128,
    [string]$OutDir = ".\runs"
)
$ErrorActionPreference = "Stop"

function Fail([string]$msg) { throw "sprt.ps1: error: $msg" }

foreach ($p in @($Fastchess, $NewEngine, $BaseEngine, $Book)) {
    if (-not (Test-Path -LiteralPath $p)) { Fail "not found: $p" }
}
foreach ($n in @($NewNet, $BaseNet)) {
    if ($n -ne "" -and -not (Test-Path -LiteralPath $n)) { Fail "net not found: $n" }
}
if ($Concurrency -lt 1) { Fail "Concurrency must be at least 1" }
$cpus = [Environment]::ProcessorCount
if (($cpus - $Concurrency) -lt 2) { Fail "Concurrency $Concurrency would leave fewer than two of the $cpus CPU threads idle" }
$bookFormat = "pgn"
if ($Book.ToLower().EndsWith(".epd")) { $bookFormat = "epd" }
elseif (-not $Book.ToLower().EndsWith(".pgn")) { Fail "book must end in .epd or .pgn: $Book" }

$newName = [IO.Path]::GetFileNameWithoutExtension($NewEngine)
$baseName = [IO.Path]::GetFileNameWithoutExtension($BaseEngine)
if ($newName -eq $baseName) { $newName = "$newName-new"; $baseName = "$baseName-base" }

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$runDir = Join-Path $OutDir "${stamp}_${newName}_vs_${baseName}"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$log = Join-Path $runDir "output.txt"
$pgn = Join-Path $runDir "games.pgn"

$argList = New-Object System.Collections.Generic.List[string]
$argList.Add("-engine"); $argList.Add("cmd=$NewEngine"); $argList.Add("name=$newName")
if ($NewNet -ne "") { $argList.Add("option.EvalFile=$NewNet") }
foreach ($o in $NewOptions) { $argList.Add("option.$o") }
$argList.Add("-engine"); $argList.Add("cmd=$BaseEngine"); $argList.Add("name=$baseName")
if ($BaseNet -ne "") { $argList.Add("option.EvalFile=$BaseNet") }
foreach ($o in $BaseOptions) { $argList.Add("option.$o") }
$argList.AddRange([string[]]@(
    "-each", "tc=$Tc", "option.Hash=$HashMb", "option.Threads=1",
    "-openings", "file=$Book", "format=$bookFormat", "order=random",
    "-srand", "$Seed",
    "-games", "2", "-repeat", "-rounds", "$Rounds",
    "-concurrency", "$Concurrency",
    "-sprt", "elo0=$Elo0", "elo1=$Elo1", "alpha=0.05", "beta=0.05", "model=normalized",
    "-pgnout", "file=$pgn"))

$cmdText = "$Fastchess " + ($argList -join " ")
Set-Content -Path (Join-Path $runDir "command.txt") -Value $cmdText -Encoding UTF8
Write-Host "Run directory: $runDir"
Write-Host "Command (record this with the result):"
Write-Host $cmdText

# PowerShell 5.1 "*>" writes UTF-16, so write the log as UTF-8 explicitly.
& $Fastchess @argList 2>&1 | ForEach-Object { "$_" } | Out-File -FilePath $log -Encoding utf8
$status = $LASTEXITCODE

$lines = Get-Content -Path $log
Write-Host ""
Write-Host "Summary (fastchess exit status $status)"
$keys = @("^Results of", "^Elo:", "^LOS:", "^Games:", "^Ptnml", "^LLR:", "SPRT", "^Finished match")
$summary = $lines | Where-Object { $l = $_; @($keys | Where-Object { $l -match $_ }).Count -gt 0 }
$summary | Select-Object -Last 12 | ForEach-Object { Write-Host $_ }
if ($status -ne 0) { Fail "fastchess exited with status $status (see $log)" }
