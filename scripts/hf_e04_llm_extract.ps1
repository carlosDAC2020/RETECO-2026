param(
    [Parameter(Mandatory)][ValidateSet('smoke','train','dev','all')][string]$Scope,
    [ValidateRange(1,64)][int]$BatchSize=16,
    [ValidateSet('30m','1h','90m','2h')][string]$Timeout='1h',
    [switch]$DryRun
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$line=Select-String -LiteralPath (Join-Path $root '.env') -Pattern '^\s*HF_TOKEN\s*=\s*(.*)$' | Select-Object -First 1
if (-not $line) { throw 'Falta HF_TOKEN en .env' }
$token=$line.Matches[0].Groups[1].Value.Trim().Trim('"').Trim("'")
if (-not $token) { throw 'HF_TOKEN está vacío' }
$inputs='runs/experiments/task_1a/e04/llm_inputs'
if (-not (Test-Path -LiteralPath (Join-Path $root "$inputs/queries.jsonl"))) { throw 'Falta queries.jsonl; ejecuta e04_llm_prepare_queries.py' }
$splits = switch ($Scope) { 'smoke' {'train'} 'train' {'train'} 'dev' {'dev'} 'all' {'train,dev'} }
$limit = if ($Scope -eq 'smoke') { '24' } else { '0' }
New-Item -ItemType Directory -Force -Path (Join-Path $root 'runs\cloud_e04_llm') | Out-Null
$label='e05-llm-{0}-{1}' -f $Scope,(Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
$argsList=@('compose','run','--rm','-T','-e','HF_TOKEN','dev','hf','jobs','run',
    '--name',$label,'--flavor','l4x1','--timeout',$Timeout,'--secrets','HF_TOKEN',
    '--volume','/workspace/scripts:/scripts',
    '--volume',"/workspace/$inputs`:/inputs",
    '--volume','/workspace/runs/cloud_e04_llm:/output:rw',
    '--env',"RETECO_RUN_LABEL=$label",'--env',"RETECO_SPLITS=$splits",'--env',"RETECO_LIMIT=$limit",'--env',"RETECO_BATCH_SIZE=$BatchSize")
if ($DryRun) { $argsList+=@('--dry-run','--format','human') } else { $argsList+=@('--detach','--format','json') }
$argsList+=@('vllm/vllm-openai:gemma4','bash','/scripts/cloud_e04_llm_extract.sh')
$old=[Environment]::GetEnvironmentVariable('HF_TOKEN','Process')
Push-Location $root
try {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$token,'Process')
    Write-Host "E05 extractor LLM: $label (L4, alcance $Scope, límite $Timeout, batch $BatchSize)"
    & docker @argsList
    if ($LASTEXITCODE -ne 0) { throw "Falló hf jobs run: $LASTEXITCODE" }
} finally {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$old,'Process')
    Pop-Location
    $token=$null
}
