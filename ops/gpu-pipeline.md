# GPU pipeline checks

## Offline comparison

Run the native CLI with CUDA on a machine with Python 3 and aiohttp. Supply the binaries in execution order. Each process uses a new temporary checkpoint, synthetic grid layouts and a dummy credential on a loopback WebSocket. No Forge connection is needed.

```sh
python ops/bench_gpu_pipeline.py A B B A --jobs 36 --n 334 --refine-every 3 --delay-ms 35
python ops/bench_gpu_pipeline.py A B B A --jobs 32 --n 730 --delay-ms 35
```

Repeat at zero added delay. Divide total layouts by total elapsed seconds for each binary and workload. Elapsed time runs from the start of the GPU loop through the last completed report. The trace's wait column includes Windows pacing. The delay applies to every request, including lease and blob reads. The fixtures reuse input blobs and exclude CPU close work, GUI helper IPC and production server load.

Compare the fingerprints for identical inputs and batch sizes. They cover candidate metadata and uploaded layout hashes in lease order. For certification parity, run each portable CLI with `--self-bench result.json` in an empty directory and compare `cpu_close_cases` excluding `sec`. Check both the literal and the entire CSV.

For a batch sweep, pass `--batch` and use broad jobs only. Try 2048, 3072 and 4096 at N=334, then 1024, 1536 and 2048 at N=730. Run the sizes in both directions. The large cc 12.x profile uses 3072 and 2048 based on desktop proxy measurements. Confirm on the target device before treating these as optimal.

## Queue interpretation

* For broad and family search, `stages[stage].prepared` is included in `pending`. A GPU requesting automatic broad work gets up to three prepared jobs. Family search has a shared target of two per GPU, capped at 32, less pending seed packs and in-flight searches. Explicit jobs and pressure controls still apply.
* The admin pipeline counters `prepared_grants` and `on_demand_grants` count automatic jobs only. A cold or depleted reserve can synthesize a job during the request. Unleased jobs are disposable and have no blob grants.
* Refine pending counts estimate work in 24-layout units. `refine_ready_groups` counts distinct N values eligible on an online GPU under the current routing policy. It does not measure idle slots. `refine_waiting_groups` and `refine_oldest_sec` show how much is held and the oldest buffered age. Close jobs enter the queue as soon as qualifying candidates arrive.

From `server/`, run `go test -run '^Test(Wave|Refine|Overdue)' .` and `go test -run '^$' -bench '^BenchmarkBroadGrant$' -benchtime=100x -count=3 .`. The microbenchmark measures the scheduler call with 1,000 synthetic targets. Background preparation still costs a target scan under the server lock.
