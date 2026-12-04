$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$line=Select-String -LiteralPath (Join-Path $root '.env') -Pattern '^\s*HF_TOKEN\s*=\s*(.*)$' | Select-Object -First 1
if (-not $line) { throw 'Falta HF_TOKEN en .env' }
$token=$line.Matches[0].Groups[1].Value.Trim().Trim('"').Trim("'")
if (-not $token) { throw 'HF_TOKEN está vacío' }
$buckets=@('cloud_gemma2_full_1a-c6f0a987','cloud_gemma2_full_1a-ba080d9d','cloud_gemma2_full_1a-53b9554d')
$old=[Environment]::GetEnvironmentVariable('HF_TOKEN','Process')
Push-Location $root
try {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$token,'Process')
    foreach ($bucket in $buckets) {
        & docker compose run --rm -T -e HF_TOKEN dev hf buckets sync "hf://buckets/CarlosAGDev/jobs-artifacts/$bucket" /workspace/runs/cloud_gemma2_full_1a
        if ($LASTEXITCODE -ne 0) { throw "Falló sincronización de $bucket" }
    }
} finally {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$old,'Process')
    Pop-Location
    $token=$null
}
