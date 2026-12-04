param(
    [ValidateSet('drones', 'remaining')]
    [string]$Scope = 'drones',
    [ValidateSet('use_available', 'skip')]
    [string]$MissingGoldPolicy = 'use_available',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$envPath = Join-Path $projectRoot '.env'
$tokenLine = Select-String -LiteralPath $envPath -Pattern '^\s*HF_TOKEN\s*=\s*(.*)$' | Select-Object -First 1
if (-not $tokenLine) { throw 'Falta HF_TOKEN en .env' }
$token = $tokenLine.Matches[0].Groups[1].Value.Trim().Trim('"').Trim("'")
if (-not $token) { throw 'HF_TOKEN está vacío en .env' }

$domains = if ($Scope -eq 'drones') {
    @('drones')
} else {
    @('biology', 'earth_science', 'economics', 'hardware', 'law', 'medicalsciences',
      'politics', 'psychology', 'robotics', 'sustainable_living')
}
$inputs = @($domains | ForEach-Object { "${_}_dev_gold.jsonl"; "${_}_dev_retrieved.jsonl" })
foreach ($name in $inputs) {
    if (-not (Test-Path -LiteralPath (Join-Path $projectRoot "runs\generation_inputs\$name"))) {
        throw "Falta $name; ejecuta scripts/prepare_generation.py"
    }
}
New-Item -ItemType Directory -Force -Path (Join-Path $projectRoot 'runs\cloud') | Out-Null
$runLabel = 'gemma4-e4b-{0}-{1}' -f $Scope, (Get-Date -AsUTC -Format 'yyyyMMddTHHmmssZ')
$timeout = if ($Scope -eq 'drones') { '1h' } else { '90m' }
$maxModelLen = if ($Scope -eq 'drones') { '8192' } else { '12288' }
$arguments = @(
    'compose', 'run', '--rm', '-T', '-e', 'HF_TOKEN', 'dev',
    'hf', 'jobs', 'run',
    '--name', $runLabel,
    '--flavor', 'l4x1',
    '--timeout', $timeout,
    '--secrets', 'HF_TOKEN',
    '--volume', '/workspace/scripts:/scripts',
    '--volume', '/workspace/runs/generation_inputs:/inputs',
    '--volume', '/workspace/runs/cloud:/output:rw',
    '--env', "RETECO_RUN_LABEL=$runLabel",
    '--env', "RETECO_SCOPE=$Scope",
    '--env', "RETECO_MISSING_GOLD_POLICY=$MissingGoldPolicy",
    '--env', "RETECO_MAX_MODEL_LEN=$maxModelLen"
)
if ($DryRun) {
    $arguments += @('--dry-run', '--format', 'human')
} else {
    $arguments += @('--detach', '--format', 'json')
}
$arguments += @('vllm/vllm-openai:gemma4', 'bash', '/scripts/cloud_generate.sh')

$previousToken = [Environment]::GetEnvironmentVariable('HF_TOKEN', 'Process')
Push-Location $projectRoot
try {
    [Environment]::SetEnvironmentVariable('HF_TOKEN', $token, 'Process')
    Write-Host "Hugging Face GPU Job: $runLabel (L4, timeout $timeout)"
    & docker @arguments
    if ($LASTEXITCODE -ne 0) { throw "Falló hf jobs run (código $LASTEXITCODE)" }
} finally {
    [Environment]::SetEnvironmentVariable('HF_TOKEN', $previousToken, 'Process')
    Pop-Location
    $token = $null
}
