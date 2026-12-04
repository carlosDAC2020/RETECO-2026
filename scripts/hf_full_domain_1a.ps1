param(
    [Parameter(Mandatory)][ValidateSet('iota','economics','history','hsm')][string]$Domain,
    [Parameter(Mandatory)][ValidateSet('512_64','1024_128')][string]$Strategy,
    [ValidateRange(1,32)][int]$BatchSize=16,
    [ValidateSet('1h','2h','3h','4h')][string]$Timeout='2h',
    [switch]$DryRun
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$line=Select-String -LiteralPath (Join-Path $root '.env') -Pattern '^\s*HF_TOKEN\s*=\s*(.*)$' | Select-Object -First 1
if (-not $line) { throw 'Falta HF_TOKEN en .env' }
$token=$line.Matches[0].Groups[1].Value.Trim().Trim('"').Trim("'")
if (-not $token) { throw 'HF_TOKEN está vacío' }
$inputDir=Join-Path $root 'runs\experiments\task_1a\pilot_inputs'
$target=Join-Path $inputDir $Domain
New-Item -ItemType Directory -Force -Path $target,(Join-Path $root 'runs\cloud_full_1a') | Out-Null
foreach ($split in @('train','dev')) {
    $name="run_1a_${split}.trec"
    Copy-Item -LiteralPath (Join-Path $root "runs\cloud\bm25-full-20261110T010737Z\baseline\track1_tempo\$Domain\$name") -Destination $target
}
$label='full-1a-{0}-{1}-{2}' -f $Domain,$Strategy,(Get-Date -AsUTC -Format 'yyyyMMddTHHmmssZ')
$argsList=@('compose','run','--rm','-T','-e','HF_TOKEN','dev','hf','jobs','run',
    '--name',$label,'--flavor','l4x1','--timeout',$Timeout,'--secrets','HF_TOKEN',
    '--volume','/workspace/scripts:/scripts',
    '--volume','/workspace/runs/experiments/task_1a/pilot_inputs:/inputs',
    '--volume','/workspace/runs/cloud_full_1a:/output:rw',
    '--env',"RETECO_RUN_LABEL=$label",'--env',"RETECO_DOMAIN=$Domain",'--env',"RETECO_STRATEGY=$Strategy",'--env',"RETECO_BATCH_SIZE=$BatchSize")
if ($DryRun) { $argsList+=@('--dry-run','--format','human') } else { $argsList+=@('--detach','--format','json') }
$argsList+=@('pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime','bash','/scripts/cloud_full_domain_1a.sh')
$old=[Environment]::GetEnvironmentVariable('HF_TOKEN','Process')
Push-Location $root
try {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$token,'Process')
    Write-Host "Full domain: $label (L4, límite $Timeout, batch $BatchSize)"
    & docker @argsList
    if ($LASTEXITCODE -ne 0) { throw "Falló hf jobs run: $LASTEXITCODE" }
} finally {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$old,'Process')
    Pop-Location
    $token=$null
}
