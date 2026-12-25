# SQLite blob storage on Docker Desktop

The server uses SQLite WAL with FULL synchronization. Concurrent uploads
share transactions and ACK after commit. Metadata and certified CSVs stay
under E:\familyforge\data. Keep the active DB, -wal and -shm together on
Linux storage. Use both Compose files every time, including image upgrades.
The override requires an existing external named volume and survives Compose
down. Do not use a Windows bind for /var/lib/familyforge or override -blob-dir.

## Offline upgrade

Run PowerShell in this checkout with Docker Desktop running. Stage the new
image separately first. Check free space in the Docker disk and on the backup
destination for a full copy plus SQLite overhead. Stop the server, retain the
old image and take a matching offline copy of the complete metadata directory
including state_meta.json, recovery logs, CSVs and the legacy blobs. Keep the
originals unchanged. Use an empty volume for the first import.

```powershell
$base = 'E:\familyforge\docker-compose.yml'
docker compose -f $base stop familyforge
docker volume create familyforge-blobs
docker run --rm --network none --mount "type=bind,src=E:\familyforge\data\blobs,dst=/old,readonly" --mount "type=volume,src=familyforge-blobs,dst=/db" --mount "type=bind,src=$PWD\ops,dst=/ops,readonly" python:3.11-slim python /ops/blob_db.py server /old /db/blobs.sqlite3
if ($LASTEXITCODE) { throw 'Import failed' }
docker compose -f $base -f ops/compose.sqlite.yml config --quiet
docker compose -f $base -f ops/compose.sqlite.yml up -d familyforge
docker inspect familyforge --format '{{range .Mounts}}{{println .Type .Name .Destination}}{{end}}'
```

Confirm `volume familyforge-blobs /var/lib/familyforge`, health, target and
win counts, new worker uploads and certification. The import validates source
SHA-256, destination rows, count and integrity before renaming. Resume an
interrupted import only with the same frozen source. For rollback stop the
server and restore the paired old image, Compose config, metadata and legacy
tree. New writes after cutover require reconciliation before rollback.

## Online export and recovery

Run `.\ops\backup-blobs.ps1` under the Docker Desktop user. It uses the
SQLite online backup API, verifies integrity and publishes a timestamped
standalone file in E:\familyforge\backups. Never copy a live main DB file
alone. Schedule after approval, for example daily at 03:00 local time.

```powershell
$script = (Resolve-Path .\ops\backup-blobs.ps1).Path
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -NonInteractive -File `"$script`""
Register-ScheduledTask -TaskName FamilyForgeBlobBackup -Action $action -Trigger (New-ScheduledTaskTrigger -Daily -At 3am) -Settings (New-ScheduledTaskSettingsSet -StartWhenAvailable)
```

Monitor LastTaskResult and available space. Each backup is full. The script
budgets for the Docker scratch file and Windows export plus 10 GiB of
headroom by default. It pins a single committed WAL snapshot while copying
inside Docker, releases the read transaction, verifies SQLite integrity and
compares SHA-256 after streaming the file to Windows. The temporary copy
exists only during export.
Pass the full path with `-Docker` if Docker Desktop is absent from PATH. Move verified
copies off E: and rotate before the disk fills. No automatic deletion. A blob
export alone is insufficient for whole-server recovery. Take coordinated
snapshots regularly by stopping the service, exporting and saving metadata,
logs and CSVs together before restarting. Restore a matching set offline to
a new volume, preserving the old one.

```powershell
$file = 'blobs-YYYYMMDD-HHMMSS.sqlite3' # replace with verified snapshot
docker volume create familyforge-blobs-restore
docker run --rm --network none --mount "type=bind,src=E:\familyforge\backups,dst=/export,readonly" --mount "type=volume,src=familyforge-blobs-restore,dst=/db" --mount "type=bind,src=$PWD\ops,dst=/ops,readonly" python:3.11-slim python /ops/blob_db.py restore "/export/$file" /db/blobs.sqlite3
if ($LASTEXITCODE) { throw 'Restore failed' }
```

Set the override's external volume name to familyforge-blobs-restore,
restore matching metadata and repeat startup checks above.

## Worker

Native workers share a single SQLite WAL cache (cache.sqlite3) per checkpoint
directory across CPU and GPU clients. Only verified elite parents requested by
the solver are admitted. Writes batch up to 64 entries or 4 MiB. When the last
mirror drops a reference, the pending or stored row is removed. SQLite reuses
the pages. Startup drops stale entries left by an interrupted session. Python
keeps the same kind of live parents in memory.

Lease inputs and pending reports own their working data. Uploads, seed packs
and one-off downloads never enter the cache. Checkpoints and the baseline CSV
remain separate. Legacy blobs directories are ignored. Do not import them.

## Reproduce the storage checks

Run `python -m unittest discover -s ops` for corrupt-source rejection, resume,
both schemas, snapshot, restore and overwrite protection. Run
`python ops/bench_storage.py build` for a historical worker disk comparison
on the drive containing build. The Python harness writes the same 1,024
distinct 12,000-byte buffers in each mode, including final database close.

For server throughput, copy `server/blob_bench_test.go` into a scratch
checkout of the old server as well. In each server directory build a Linux
test executable with GOOS=linux, GOARCH=amd64, CGO_ENABLED=0 and
`go test -buildvcs=false -c -o upload.test`. Run inside a disposable Linux
container with GOMAXPROCS=16 and TMPDIR on the intended scratch mount.
Use `./upload.test -test.run=^$ -test.bench=BenchmarkBlobUpload -test.benchtime=512x`.
Use a separate Windows bind for the old code and an empty named volume
for the new code. These numbers measure aggregate throughput of concurrent
Put calls, excluding HTTP and the solver. Never benchmark on production data.
