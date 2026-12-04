# SPDX-License-Identifier: AGPL-3.0-or-later
<#
.SYNOPSIS
Crash, illegal-move and time-loss test: one engine plays itself with fastchess (Windows PowerShell 5.1).
Exit status 0 only when all games finished and no problem was found.
.EXAMPLE
.\gauntlet.ps1 -Fastchess <path-to-fastchess> -Engine <engine.exe> -Book <book.pgn> -Concurrency 6
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Fastchess,
    [Parameter(Mandatory = $true)][string]$Engine,
    [Parameter(Mandatory = $true)][string]$Book,
    [string]$Net = "",
    [string[]]$Options = @(),       # extra UCI options for both engines, "Name=Value"
    [string]$Tc = "10+0.1",
    [int]$Concurrency = 1,
    [int]$Games = 1000,             # even
    [int]$HashMb = 16,
    [int]$Seed = 20261128,
    [string]$OutDir = ".\runs"
)
$ErrorActionPreference = "Stop"

function Fail([string]$msg) { throw "gauntlet.ps1: error: $msg" }

foreach ($p in @($Fastchess, $Engine, $Book)) {
    if (-not (Test-Path -LiteralPath $p)) { Fail "not found: $p" }
}
if ($Net -ne "" -and -not (Test-Path -LiteralPath $Net)) { Fail "net not found: $Net" }
if ($Games -lt 2 -or ($Games % 2) -ne 0) { Fail "Games must be a positive even number: $Games" }
if ($Concurrency -lt 1) { Fail "Concurrency must be at least 1" }
$cpus = [Environment]::ProcessorCount
if (($cpus - $Concurrency) -lt 2) { Fail "Concurrency $Concurrency would leave fewer than two of the $cpus CPU threads idle" }
$bookFormat = "pgn"
if ($Book.ToLower().EndsWith(".epd")) { $bookFormat = "epd" }
elseif (-not $Book.ToLower().EndsWith(".pgn")) { Fail "book must end in .epd or .pgn: $Book" }

$name = [IO.Path]::GetFileNameWithoutExtension($Engine)
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$runDir = Join-Path $OutDir "${stamp}_gauntlet_${name}"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$log = Join-Path $runDir "output.txt"
$pgn = Join-Path $runDir "games.pgn"
$rounds = [int]($Games / 2)

$argList = New-Object System.Collections.Generic.List[string]
foreach ($suffix in @("a", "b")) {
    $argList.Add("-engine"); $argList.Add("cmd=$Engine"); $argList.Add("name=$name-$suffix")
    if ($Net -ne "") { $argList.Add("option.EvalFile=$Net") }
    foreach ($o in $Options) { $argList.Add("option.$o") }
}
$argList.AddRange([string[]]@(
    "-each", "tc=$Tc", "option.Hash=$HashMb", "option.Threads=1",
    "-openings", "file=$Book", "format=$bookFormat", "order=random",
    "-srand", "$Seed",
    "-games", "2", "-repeat", "-rounds", "$rounds",
    "-concurrency", "$Concurrency",
    "-pgnout", "file=$pgn"))

$cmdText = "$Fastchess " + ($argList -join " ")
Set-Content -Path (Join-Path $runDir "command.txt") -Value $cmdText -Encoding UTF8
Write-Host "Run directory: $runDir"
Write-Host "Command (record this with the result):"
Write-Host $cmdText

# PowerShell 5.1 "*>" writes UTF-16, so write the log as UTF-8 explicitly.
& $Fastchess @argList 2>&1 | ForEach-Object { "$_" } | Out-File -FilePath $log -Encoding utf8
$status = $LASTEXITCODE

if (-not (Test-Path -LiteralPath $pgn)) { Fail "fastchess produced no PGN file (exit status $status)" }
$pgnLines = @(Get-Content -Path $pgn)
$logLines = @(Get-Content -Path $log)

function Count-Result([string]$value) {
    return @($pgnLines | Where-Object { $_ -eq "[Result `"$value`"]" }).Count
}
$finished = @($pgnLines | Where-Object { $_.StartsWith('[Result "') }).Count
$whiteWins = Count-Result "1-0"
$blackWins = Count-Result "0-1"
$draws = Count-Result "1/2-1/2"
$unfinished = Count-Result "*"

# Heuristic: game-end reasons are searched case-insensitively in the PGN and the console log;
# the larger count is used. Verify the wording against a deliberately broken engine.
function Count-Words([string]$pattern) {
    $a = @($pgnLines | Where-Object { $_ -match $pattern }).Count
    $b = @($logLines | Where-Object { $_ -match $pattern }).Count
    if ($a -gt $b) { return $a }
    return $b
}
$crashes = Count-Words "(?i)disconnect|crash"
$illegal = Count-Words "(?i)illegal"
$timeouts = Count-Words "(?i)loses on time|timeout"

Write-Host ""
Write-Host "Gauntlet summary for $name"
Write-Host "  games requested : $Games"
Write-Host "  games finished  : $finished"
Write-Host "  white wins      : $whiteWins"
Write-Host "  black wins      : $blackWins"
Write-Host "  draws           : $draws"
Write-Host "  unfinished      : $unfinished"
Write-Host "  crashes         : $crashes"
Write-Host "  illegal moves   : $illegal"
Write-Host "  time losses     : $timeouts"
Write-Host "  fastchess status: $status"

$failed = $false
if ($finished -ne $Games) { Write-Host "FAIL: $finished games finished, $Games requested"; $failed = $true }
if ($unfinished -ne 0) { Write-Host "FAIL: $unfinished games have no result"; $failed = $true }
if ($crashes -ne 0) { Write-Host "FAIL: $crashes crash or disconnect events"; $failed = $true }
if ($illegal -ne 0) { Write-Host "FAIL: $illegal illegal moves"; $failed = $true }
if ($timeouts -ne 0) { Write-Host "FAIL: $timeouts time losses"; $failed = $true }
if ($status -ne 0) { Write-Host "FAIL: fastchess exited with status $status"; $failed = $true }
if ($failed) { exit 1 }
Write-Host "PASS"
