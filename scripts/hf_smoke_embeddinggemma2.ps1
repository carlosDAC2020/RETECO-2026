param([switch]$DryRun)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$line=Select-String -LiteralPath (Join-Path $root '.env') -Pattern '^\s*HF_TOKEN\s*=\s*(.*)$' | Select-Object -First 1
if (-not $line) { throw 'Falta HF_TOKEN en .env' }
$token=$line.Matches[0].Groups[1].Value.Trim().Trim('"').Trim("'")
if (-not $token) { throw 'HF_TOKEN está vacío' }
$inputDir=Join-Path $root 'runs\experiments\task_1a\pilot_inputs'
if (-not (Test-Path -LiteralPath (Join-Path $inputDir 'long_query_review.jsonl'))) { throw 'Faltan consultas largas preparadas' }
$label='gemma2-smoke-1a-{0}' -f (Get-Date -AsUTC -Format 'yyyyMMddTHHmmssZ')
New-Item -ItemType Directory -Force -Path (Join-Path $root 'runs\cloud_gemma2_smoke') | Out-Null
$argsList=@('compose','run','--rm','-T','-e','HF_TOKEN','dev','hf','jobs','run',
    '--name',$label,'--flavor','l4x1','--timeout','30m','--secrets','HF_TOKEN',
    '--volume','/workspace/scripts:/scripts',
    '--volume','/workspace/runs/experiments/task_1a/pilot_inputs:/inputs',
    '--volume','/workspace/runs/cloud_gemma2_smoke:/output:rw',
    '--env',"RETECO_RUN_LABEL=$label")
if ($DryRun) { $argsList+=@('--dry-run','--format','human') } else { $argsList+=@('--detach','--format','json') }
$argsList+=@('pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime','bash','/scripts/cloud_smoke_embeddinggemma2.sh')
$old=[Environment]::GetEnvironmentVariable('HF_TOKEN','Process')
Push-Location $root
try {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$token,'Process')
    Write-Host "EmbeddingGemma 2 smoke: $label (L4, límite 30m)"
    & docker @argsList
    if ($LASTEXITCODE -ne 0) { throw "Falló hf jobs run: $LASTEXITCODE" }
} finally {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$old,'Process')
    Pop-Location
    $token=$null
}
