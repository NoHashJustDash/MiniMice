# SPDX-License-Identifier: AGPL-3.0-or-later
<#
.SYNOPSIS
Lazy SMP scaling: runs the engine's bench with several thread counts and reports Nodes/second
and speed-up versus 1 thread (Windows PowerShell 5.1). Optionally plays N threads vs 1 thread.
.EXAMPLE
.\smp_scaling.ps1 -Engine <engine.exe> -Net <net.nnue> -Threads 1,2,4,8
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Engine,
    [string]$Net = "",
    [int[]]$Threads = @(1, 2, 4, 8),
    [int]$HashMb = 256,
    [switch]$Match,                  # also play a fastchess match of each N threads against 1 thread
    [string]$Fastchess = "",
    [string]$Book = "",
    [string]$Tc = "10+0.1",
    [int]$Pairs = 50,
    [int]$Concurrency = 1,
    [int]$Seed = 20261128
)
$ErrorActionPreference = "Stop"
function Fail([string]$msg) { throw "smp_scaling.ps1: error: $msg" }

if (-not (Test-Path -LiteralPath $Engine)) { Fail "engine not found: $Engine" }
if ($Net -ne "" -and -not (Test-Path -LiteralPath $Net)) { Fail "net not found: $Net" }
if ($Threads.Count -eq 0 -or $Threads[0] -ne 1) { Fail "Threads must start with 1 (the baseline)" }

$results = @()
foreach ($t in $Threads) {
    $cmds = @("uci")
    if ($Net -ne "") { $cmds += "setoption name EvalFile value $Net" }
    $cmds += "setoption name Hash value $HashMb"
    $cmds += "setoption name Threads value $t"
    $cmds += "isready"
    $cmds += "bench"
    $cmds += "quit"
    $out = ($cmds -join "`n") | & $Engine 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { Fail "engine exited with status $LASTEXITCODE for Threads=$t" }
    $nps = $null
    $nodes = $null
    foreach ($line in $out) {
        if ($line -match '^Nodes/second:\s*(\d+)') { $nps = [double]$Matches[1] }
        if ($line -match '^Nodes searched:\s*(\d+)') { $nodes = [double]$Matches[1] }
    }
    if ($null -eq $nps) { Fail "no 'Nodes/second' line in the bench output for Threads=$t" }
    $results += [pscustomobject]@{ Threads = $t; Nodes = $nodes; NodesPerSecond = $nps; Speedup = 0.0 }
}
$base = $results[0].NodesPerSecond
foreach ($r in $results) { $r.Speedup = [math]::Round($r.NodesPerSecond / $base, 2) }
Write-Host "Bench scaling (nodes/second; speed-up versus 1 thread)"
$results | Format-Table -AutoSize | Out-String | Write-Host

if ($Match) {
    if ($Fastchess -eq "" -or $Book -eq "") { Fail "-Match needs -Fastchess and -Book" }
    foreach ($p in @($Fastchess, $Book)) { if (-not (Test-Path -LiteralPath $p)) { Fail "not found: $p" } }
    $bookFormat = "pgn"
    if ($Book.ToLower().EndsWith(".epd")) { $bookFormat = "epd" }
    foreach ($t in $Threads) {
        if ($t -eq 1) { continue }
        $a = New-Object System.Collections.Generic.List[string]
        foreach ($th in @($t, 1)) {
            $a.Add("-engine"); $a.Add("cmd=$Engine"); $a.Add("name=threads$th-" + $(if ($th -eq $t -and $th -ne 1) { "test" } else { "base" }))
            if ($Net -ne "") { $a.Add("option.EvalFile=$Net") }
            $a.Add("option.Threads=$th")
        }
        $a.AddRange([string[]]@("-each", "tc=$Tc", "option.Hash=$HashMb",
            "-openings", "file=$Book", "format=$bookFormat", "order=random", "-srand", "$Seed",
            "-rounds", "$Pairs", "-games", "2", "-repeat", "-concurrency", "$Concurrency"))
        Write-Host "Match: $t threads vs 1 thread"
        $mo = & $Fastchess @a 2>&1 | ForEach-Object { "$_" }
        if ($LASTEXITCODE -ne 0) { Fail "fastchess exited with status $LASTEXITCODE" }
        $mo | Where-Object { $_ -match '^(Elo:|Games:|Ptnml)' } | ForEach-Object { Write-Host $_ }
    }
}
