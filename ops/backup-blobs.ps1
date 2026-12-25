param([string]$Volume = "familyforge-blobs", [string]$Directory = "E:\familyforge\backups",
      [string]$Docker = "docker.exe", [long]$ReserveBytes = 10GB)
$ErrorActionPreference = "Stop"
& $Docker volume inspect $Volume | Out-Null
if ($LASTEXITCODE) { throw "Missing blob volume" }
New-Item -ItemType Directory -Force -Path $Directory | Out-Null
$size = & $Docker run --rm --network none --mount "type=volume,src=$Volume,dst=/db,readonly" python:3.11-slim python -c "import os; print(sum(os.stat('/db/'+f).st_size for f in os.listdir('/db') if f.startswith('blobs.sqlite3')))"
if ($LASTEXITCODE -or [long]$size -le 0) { throw "Cannot size blob database" }
# The Docker disk and Windows export can share the same physical drive.
if ((Get-Item -LiteralPath $Directory).PSDrive.Free -lt (2 * [long]$size + $ReserveBytes)) {
    throw "Insufficient free space for full export and reserve"
}
$name = "blobs-" + [DateTime]::UtcNow.ToString("yyyyMMdd-HHmmss") + ".sqlite3"
& $Docker run --rm --network none --mount "type=volume,src=$Volume,dst=/db" --mount "type=bind,src=$Directory,dst=/export" --mount "type=bind,src=$PSScriptRoot,dst=/ops,readonly" python:3.11-slim python /ops/blob_db.py export /db/blobs.sqlite3 "/export/$name"
if ($LASTEXITCODE) { throw "Blob snapshot failed" }
