param([string]$Volume = "familyforge-blobs", [string]$Directory = "E:\familyforge\backups")
$ErrorActionPreference = "Stop"
docker volume inspect $Volume | Out-Null
if ($LASTEXITCODE) { throw "Missing blob volume" }
New-Item -ItemType Directory -Force -Path $Directory | Out-Null
$name = "blobs-" + [DateTime]::UtcNow.ToString("yyyyMMdd-HHmmss") + ".sqlite3"
docker run --rm --network none --mount "type=volume,src=$Volume,dst=/db" --mount "type=bind,src=$Directory,dst=/export" --mount "type=bind,src=$PSScriptRoot,dst=/ops,readonly" python:3.11-slim python /ops/blob_db.py backup /db/blobs.sqlite3 "/export/$name"
if ($LASTEXITCODE) { throw "Blob snapshot failed" }
