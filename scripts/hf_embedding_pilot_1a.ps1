param([switch]$DryRun)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$line=Select-String -LiteralPath (Join-Path $root '.env') -Pattern '^\s*HF_TOKEN\s*=\s*(.*)$' | Select-Object -First 1
if (-not $line) { throw 'Falta HF_TOKEN en .env' }
$token=$line.Matches[0].Groups[1].Value.Trim().Trim('"').Trim("'")
if (-not $token) { throw 'HF_TOKEN está vacío' }
$inputDir=Join-Path $root 'runs\experiments\task_1a\pilot_inputs'
$outputDir=Join-Path $root 'runs\cloud_embedding_pilot_1a'
New-Item -ItemType Directory -Force -Path $inputDir,$outputDir | Out-Null
Copy-Item -LiteralPath (Join-Path $root 'runs\cloud_chunks_1a\chunks-1a-20261111T013022Z\long_query_review.jsonl') -Destination $inputDir
foreach ($domain in @('iota','economics','history','hsm')) {
    $target=Join-Path $inputDir $domain
    New-Item -ItemType Directory -Force -Path $target | Out-Null
    foreach ($split in @('train','dev')) {
        $name="run_1a_${split}.trec"
        Copy-Item -LiteralPath (Join-Path $root "runs\cloud\bm25-full-20261110T010737Z\baseline\track1_tempo\$domain\$name") -Destination $target
    }
}
$label='embedding-1a-{0}' -f (Get-Date -AsUTC -Format 'yyyyMMddTHHmmssZ')
$argsList=@('compose','run','--rm','-T','-e','HF_TOKEN','dev','hf','jobs','run',
    '--name',$label,'--flavor','l4x1','--timeout','2h','--secrets','HF_TOKEN',
    '--volume','/workspace/scripts:/scripts',
    '--volume','/workspace/runs/experiments/task_1a/pilot_inputs:/inputs',
    '--volume','/workspace/runs/cloud_embedding_pilot_1a:/output:rw',
    '--env',"RETECO_RUN_LABEL=$label")
if ($DryRun) { $argsList+=@('--dry-run','--format','human') } else { $argsList+=@('--detach','--format','json') }
$argsList+=@('pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime','bash','/scripts/cloud_embedding_pilot_1a.sh')
$old=[Environment]::GetEnvironmentVariable('HF_TOKEN','Process')
Push-Location $root
try {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$token,'Process')
    Write-Host "Piloto EmbeddingGemma: $label (L4, límite 2h)"
    & docker @argsList
    if ($LASTEXITCODE -ne 0) { throw "Falló hf jobs run: $LASTEXITCODE" }
} finally {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$old,'Process')
    Pop-Location
    $token=$null
}
