$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$line=Select-String -LiteralPath (Join-Path $root '.env') -Pattern '^\s*HF_TOKEN\s*=\s*(.*)$' | Select-Object -First 1
if (-not $line) { throw 'Falta HF_TOKEN en .env' }
$token=$line.Matches[0].Groups[1].Value.Trim().Trim('"').Trim("'")
if (-not $token) { throw 'HF_TOKEN está vacío' }
$buckets=@('cloud_full_1a-30bae462','cloud_full_1a-0572480e','cloud_full_1a-31d49f96','cloud_full_1a-a46124ef')
$old=[Environment]::GetEnvironmentVariable('HF_TOKEN','Process')
Push-Location $root
try {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$token,'Process')
    foreach ($bucket in $buckets) {
        & docker compose run --rm -T -e HF_TOKEN dev hf buckets sync "hf://buckets/CarlosAGDev/jobs-artifacts/$bucket" /workspace/runs/cloud_full_1a
        if ($LASTEXITCODE -ne 0) { throw "Falló la sincronización de $bucket" }
    }
} finally {
    [Environment]::SetEnvironmentVariable('HF_TOKEN',$old,'Process')
    Pop-Location
    $token=$null
}
