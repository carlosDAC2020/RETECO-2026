param(
    [ValidateSet('launch', 'inspect', 'logs', 'wait', 'sync')]
    [string]$Action = 'launch',
    [ValidateSet('smoke', 'full')]
    [string]$Scope = 'smoke',
    [string]$JobId,
    [string]$BucketUri,
    [int]$Tail = 30,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$envPath = Join-Path $projectRoot '.env'
$tokenLine = Select-String -LiteralPath $envPath -Pattern '^\s*HF_TOKEN\s*=\s*(.*)$' | Select-Object -First 1
if (-not $tokenLine) { throw 'Falta HF_TOKEN en .env' }
$token = $tokenLine.Matches[0].Groups[1].Value.Trim().Trim('"').Trim("'")
if (-not $token) { throw 'HF_TOKEN está vacío en .env' }

New-Item -ItemType Directory -Force -Path (Join-Path $projectRoot 'runs\cloud') | Out-Null
$arguments = @('compose', 'run', '--rm', '-T', '-e', 'HF_TOKEN', 'dev', 'hf')
switch ($Action) {
    launch {
        $runLabel = 'bm25-{0}-{1}' -f $Scope, (Get-Date -AsUTC -Format 'yyyyMMddTHHmmssZ')
        $flavor = if ($Scope -eq 'smoke') { 'cpu-basic' } else { 'cpu-upgrade' }
        $timeout = if ($Scope -eq 'smoke') { '30m' } else { '6h' }
        Write-Host "Hugging Face Job: $runLabel ($flavor, timeout $timeout)"
        $arguments += @(
            'jobs', 'run',
            '--name', $runLabel,
            '--flavor', $flavor,
            '--timeout', $timeout,
            '--volume', '/workspace/scripts:/scripts',
            '--volume', '/workspace/docker:/docker',
            '--volume', '/workspace/runs/cloud:/output:rw',
            '--env', "RETECO_SCOPE=$Scope",
            '--env', "RETECO_RUN_LABEL=$runLabel"
        )
        if ($DryRun) {
            $arguments += @('--dry-run', '--format', 'human')
        } else {
            $arguments += @('--detach', '--format', 'json')
        }
        $arguments += @('eclipse-temurin:21-jdk-noble', 'bash', '/scripts/cloud_baseline.sh')
    }
    inspect {
        if (-not $JobId) { throw 'Indica -JobId para inspect' }
        $arguments += @('jobs', 'inspect', $JobId, '--format', 'json')
    }
    logs {
        if (-not $JobId) { throw 'Indica -JobId para logs' }
        $arguments += @('jobs', 'logs', '--tail', [string]$Tail, $JobId)
    }
    wait {
        if (-not $JobId) { throw 'Indica -JobId para wait' }
        $arguments += @('jobs', 'wait', $JobId)
    }
    sync {
        if ($BucketUri -notmatch '^hf://buckets/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$') {
            throw 'Indica -BucketUri con la ruta completa del bucket de resultados'
        }
        $arguments += @('buckets', 'sync', $BucketUri, '/workspace/runs/cloud')
    }
}

$previousToken = [Environment]::GetEnvironmentVariable('HF_TOKEN', 'Process')
Push-Location $projectRoot
try {
    [Environment]::SetEnvironmentVariable('HF_TOKEN', $token, 'Process')
    & docker @arguments
    if ($LASTEXITCODE -ne 0) { throw "Falló hf $Action (código $LASTEXITCODE)" }
} finally {
    [Environment]::SetEnvironmentVariable('HF_TOKEN', $previousToken, 'Process')
    Pop-Location
    $token = $null
}
