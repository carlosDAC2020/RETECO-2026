param(
    [Parameter(Mandatory)][ValidateSet('train','dev')][string]$Split,
    [ValidateRange(1,128)][int]$BatchSize=32,
    [ValidateSet('30m','1h','2h')][string]$Timeout='1h',
    [switch]$DryRun
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$line=Select-String -LiteralPath (Join-Path $root '.env') -Pattern '^\s*HF_TOKEN\s*=\s*(.*)$' | Select-Object -First 1
if (-not $line) { throw 'Falta HF_TOKEN en .env' }
$token=$line.Matches[0].Groups[1].Value.Trim().Trim('"').Trim("'")
if (-not $token) { throw 'HF_TOKEN está vacío' }
$inputs="runs/experiments/task_1a/e04/inputs_$Split"
if (-not (Test-Path -LiteralPath (Join-Path $root "$inputs/pairs.jsonl"))) { throw "Falta $inputs/pairs.jsonl; ejecuta e04_prepare_inputs.py" }
New-Item -ItemType Directory -Force -Path (Join-Path $root 'runs\cloud_e04') | Out-Null
$label='e04-rerank-{0}-{1}' -f $Split,(Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
$argsList=@('compose','run','--rm','-T','-e','HF_TOKEN','dev','hf','jobs','run',
    '--name',$label,'--flavor','l4x1','--timeout',$Timeout,'--secrets','HF_TOKEN',
    '--volume','/workspace/scripts:/scripts',
    '--volume',"/workspace/$inputs`:/inputs",
    '--volume','/workspace/runs/cloud_e04:/output:rw',
    '--env',"RETECO_RUN_LABEL=$label",'--env',"RETECO_BATCH_SIZE=$BatchSize")
if ($DryRun) { $argsList+=@('--dry-run','--format','human') } else { $argsList+=@('--detach','--format','json') }
$argsList+=@('pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime','bash','/scripts/cloud_e04_rerank.sh')
$old=[Environment]::GetEnvironmentVariable('HF_TOKEN','Process')
Push-Location $root
try {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$token,'Process')
    Write-Host "E04 reranker: $label (L4, límite $Timeout, batch $BatchSize, split $Split)"
    & docker @argsList
    if ($LASTEXITCODE -ne 0) { throw "Falló hf jobs run: $LASTEXITCODE" }
} finally {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$old,'Process')
    Pop-Location
    $token=$null
}
