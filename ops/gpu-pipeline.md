# Worker pipeline checks

## Offline comparison

Run the CUDA or Metal CLI on a machine with Python 3 and aiohttp. Supply the binaries in execution order. Each process uses a new temporary checkpoint, synthetic grid layouts and a dummy credential on a loopback WebSocket. No Forge connection is needed.

```sh
python ops/bench_gpu_pipeline.py A B B A --jobs 36 --n 334 --refine-every 3 --delay-ms 35
python ops/bench_gpu_pipeline.py A B B A --jobs 32 --n 730 --delay-ms 35
python ops/bench_gpu_pipeline.py A B --jobs 24 --n 147 --batch 256 --refine-every 2 --delay-ms 35 --varied
python ops/bench_gpu_pipeline.py B --jobs 24 --n 147 --batch 256 --refine-every 2 --delay-ms 35 --varied --legacy
```

Repeat at zero added delay. Divide total layouts by total elapsed seconds for each binary and workload. Elapsed time runs from the start of the GPU loop through the last completed report. The trace's wait column includes Windows pacing. The delay applies to every request, including lease and blob reads. The fixtures exclude CPU close work, GUI helper IPC and production server load.

Use `--varied` for 64 perturbed seeds per broad job and 24 distinct layouts per refine job. The default reuses grid layouts. Use `--legacy` to exercise separate downloads and uploads with a new worker. The replay counts lease, blob and report requests in `calls`. The `message_bytes` total covers both directions including worker headers and excludes WebSocket framing, TLS, connection setup and sync traffic.

Compare the fingerprints for identical inputs and batch sizes. They cover candidate metadata and uploaded layout hashes in lease order. For certification parity, run each portable CLI with `--self-bench result.json` in an empty directory and compare `cpu_close_cases` excluding `sec`. Check both the literal and the entire CSV.

For a batch sweep, pass `--batch` and use broad jobs only. Try 2048, 3072 and 4096 at N=334, then 1024, 1536 and 2048 at N=730. Run the sizes in both directions. The large cc 12.x profile uses 3072 and 2048 based on desktop proxy measurements. Confirm on the target device before treating these as optimal.

## CPU replay

Use one CPU slot to compare ordered output hashes from two CLI builds. The elapsed time covers the first lease request through the last report reply on the loopback server. Each family job uses a shared parent and requests 64 seeds by default. Close jobs use two layouts below N=500 and one otherwise. Use `--close-budget 32` to run with the normal closer budget. The replay defaults to zero seconds to isolate transfer costs. Add `--workers 4` to exercise concurrent slots or `--legacy` to disable bundles.

```sh
python ops/bench_gpu_pipeline.py A B --cpu-stage family_search --jobs 12 --n 147 --varied --delay-ms 35
python ops/bench_gpu_pipeline.py A B --cpu-stage close_certify --jobs 12 --n 39 --varied --delay-ms 35 --close-budget 32
```

From `server/`, run `FF_TEST_CPU_WORKER=/absolute/path/to/familyforge_v3_native go test -v -run 'TestNativeCPUTransport|TestCPUWorkerBundles' .` with a supported worker build. The integration test checks a strict win, an ordinary close and two family searches on a temporary coordinator.

## WebSocket transport

The C++ worker advertises gzip support with the `X-Worker-Gzip` header set to `1`. The coordinator compresses successful JSON replies of at least 1 KiB when that saves bytes. The reply header flags compressed bodies. The existing blob and baseline download paths negotiate compression separately.

CPU workers request `cpu_bundle`. When the server echoes the flag, it can attach little-endian FP64 close inputs in item order, or up to 14 family parents after the lease JSON line and LF. The zero-based `parent_indices` refer to the concatenation of `elites` and `neighbor_elites`. The server remembers up to 256 recently offered hashes per socket. Workers validate parent hashes and fetch any cache misses separately.

A WebSocket `POST /api/v3/cpu-report` carries a JSON line, LF, the FP32 seed pack for family search and any FP64 results in candidate order. The maximum body size is 8 MiB before and after decompression, with up to 256 seeds and 16 results. A slot can queue one lease behind the report. It waits for the report acknowledgment before running the next job. Close jobs with strict wins retain separate uploads and stream wins before the final report. Empty close reports use the standard report endpoint.

For broad and refine jobs the worker requests `gpu_bundle` on the lease. When the server echoes the flag, the lease body can include a binary attachment after the JSON line and LF. This contains either a little-endian FP32 seed pack or little-endian FP64 layouts in input order. Missing or oversized packs (over 8 MiB) use individual downloads. Each layout retains its original SHA-256 identity, with a single hash for a seed pack.

When the flag is echoed and survivors exist, the worker sends a single WebSocket `POST /api/v3/gpu-report` with a JSON line, LF and FP64 layouts in candidate order. The body may be gzipped. The server limits the body to 1 MiB before and after decompression and accepts up to 16 candidates. It checks the lease and every hash before committing the blobs together. Empty reports and workers that receive no flag use `/api/v3/report`. Either side can be upgraded first.

To test the coordinator with a real GPU, set `FF_TEST_GPU_WORKER` to the absolute path of a CLI built with a supported `FF_WORKER_BUILD` and run `go test -v -run 'TestNativeGPUTransport|TestGPUReportBundle|TestWorkerJSONGzipNegotiation' .` from `server/`. The test uses a temporary database and a loopback server.

## Queue interpretation

* For broad and family search, `stages[stage].prepared` is included in `pending`. A GPU requesting automatic broad work gets up to three prepared jobs. Family search has a shared target of two per GPU, capped at 32, less pending seed packs and in-flight searches. Explicit jobs and pressure controls still apply.
* The admin pipeline counters `prepared_grants` and `on_demand_grants` count automatic jobs only. A cold or depleted reserve can synthesize a job during the request. Unleased jobs are disposable and have no blob grants.
* Refine pending counts estimate work in 24-layout units. `refine_ready_groups` counts distinct N values eligible on an online GPU under the current routing policy. It does not measure idle slots. `refine_waiting_groups` and `refine_oldest_sec` show how much is held and the oldest buffered age. Close jobs enter the queue as soon as qualifying candidates arrive.

From `server/`, run `go test -run '^Test(Wave|Refine|Overdue)' .` and `go test -run '^$' -bench '^BenchmarkBroadGrant$' -benchtime=100x -count=3 .`. The microbenchmark measures the scheduler call with 1,000 synthetic targets. Background preparation still costs a target scan under the server lock.
