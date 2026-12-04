param([switch]$DryRun)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$line = Select-String -LiteralPath (Join-Path $root '.env') -Pattern '^\s*HF_TOKEN\s*=\s*(.*)$' | Select-Object -First 1
if (-not $line) { throw 'Falta HF_TOKEN en .env' }
$token = $line.Matches[0].Groups[1].Value.Trim().Trim('"').Trim("'")
if (-not $token) { throw 'HF_TOKEN está vacío' }
$label = 'audit-1a-{0}' -f (Get-Date -AsUTC -Format 'yyyyMMddTHHmmssZ')
$argsList = @('compose','run','--rm','-T','-e','HF_TOKEN','dev','hf','jobs','run',
    '--name',$label,'--flavor','cpu-upgrade','--timeout','2h','--secrets','HF_TOKEN',
    '--volume','/workspace/scripts:/scripts',
    '--volume','/workspace/experiments/task_1a:/config',
    '--volume','/workspace/runs/experiments/task_1a/lengths:/previous',
    '--volume','/workspace/runs/cloud:/output:rw',
    '--env',"RETECO_RUN_LABEL=$label")
if ($DryRun) { $argsList += @('--dry-run','--format','human') }
else { $argsList += @('--detach','--format','json') }
$argsList += @('python:3.12-slim','bash','/scripts/cloud_audit_1a.sh')
$old = [Environment]::GetEnvironmentVariable('HF_TOKEN','Process')
Push-Location $root
try {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$token,'Process')
    Write-Host "Auditoría 1a: $label (cpu-upgrade; límite 2h)"
    & docker @argsList
    if ($LASTEXITCODE -ne 0) { throw "Falló hf jobs run: $LASTEXITCODE" }
} finally {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$old,'Process')
    Pop-Location
    $token = $null
}
