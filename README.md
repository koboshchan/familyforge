# FamilyForge

FamilyForge is a distributed heterogeneous CPU + GPU solver for 2D unit-square packing. It coordinates mixed compute fleets—cloud GPUs, multi-core desktops, and laptops—around a shared live state mirror so each device runs the solver stages best suited to its hardware without duplicating basin exploration.

This repository contains:

- **`native/`** — Drop-in pure C++17 + CUDA C++ (Linux/Windows) / Apple Metal (macOS Apple Silicon) worker (`familyforge_v3_native`, with desktop GUIs on Windows and macOS), with zero Python or PyTorch dependencies at runtime.
- **`server/`** — Go v3 coordinator (`familyforge-server`) providing capability-aware leasing, persistent multiplexed `/api/v3/ws` worker WebSockets, per-person revocable worker-only Bearer tokens (`ffw_...`), content-addressed gzip blob storage, UCB auto-wave scheduling, `/api/v3/sync` state replication, an AI assistant setup guide (`/llms.txt`), and a public aggregate stats page (`/` and `/api/public/stats`).
- **`python/`** — Reference Python/PyTorch worker (`familyforge-worker`) implementing the same v3 wire protocol.

---

## Prebuilt Downloads & Quickstart

Self-contained prebuilt binaries (with zero external Python, CUDA Toolkit, or Homebrew runtime dependencies) are automatically built and published by GitHub Actions on [**GitHub Releases (`releases/latest`)**](https://github.com/koboshchan/familyforge/releases/latest):

- **Windows 10/11 (`x64`, NVIDIA CUDA + CPU fallback):** `familyforge-worker-windows-x64-cuda.zip` (`familyforge_v3_gui.exe` + `familyforge_v3_native.exe` + bundled runtime DLLs)
- **macOS Apple Silicon (`arm64`, desktop GUI + CLI, Metal GPU + CPU):** `familyforge-worker-macos-arm64-metal.tar.gz` (`FamilyForge Worker.app`, `familyforge_v3_native`)
- **Linux (`x86_64`, NVIDIA CUDA + CPU fallback):** `familyforge-worker-linux-x86_64-cuda.tar.gz` (`familyforge_v3_native`)
- **AI Assistant Onboarding Guide:** Point any coding agent or LLM assistant to `https://forge.kjt.lol/llms.txt` to detect hardware, verify `SHA256SUMS.txt`, configure a personal `ffw_...` worker token, and launch the worker.

---

## Architecture

FamilyForge splits packing search into four decoupled stages connected through content-addressed binary blobs (`SHA-256`, gzipped on the wire) and a live ` closed_basins` / `top_elites` mirror:

```text
  CPU Workers                     CUDA GPUs                       CPU Workers
┌─────────────────┐          ┌──────────────────┐           ┌──────────────────┐
│  family_search  │ ──f32──▶ │  squeeze_broad   │ ──f64───▶ │                  │
│                 │   pack   │  (Stage 1 Adam)  │  top-K    │                  │
│ • König MIS     │          └────────┬─────────┘           │  close_certify   │
│   donor splice  │                   │ RefineBuffer        │                  │
│ • 2D seg-tree   │                   ▼                     │ • Elastic 4c-SQP │
│   k-subset crop │          ┌──────────────────┐           │ • PHR-ALM        │
│ • Motif peel &  │          │  squeeze_refine  │ ──f64───▶ │ • Sparse 4c-SOC  │
│   cross-graft   │          │ (Stage 2 FP64    │  refined  │ • 106-bit + CSV  │
└─────────────────┘          │  PHR-ALM+L-BFGS) │           │   certification  │
                             └──────────────────┘           └────────┬─────────┘
                                                                     │
                             ◀────── /api/v3/sync (elites & dedup) ──┘
```

- **`family_search` (CPU):** Builds `(K, n, 3)` structural seed packs via Hopcroft-Karp bipartite König donor splicing, 3-donor branch-and-bound seam patching, $O(N \log N)$ 2D sweep-line lazy segment-tree `compact_k_subset` cropping, and motif evolution.
- **`squeeze_broad` (GPU Stage 1):** Fans seed packs out to `B = 1024..8192` layouts on device and runs fused shared-memory Verlet + analytic SAT/wall Adam relaxation.
- **`squeeze_refine` (GPU Stage 2 FP64):** Aggregates Stage-1 survivors across batches and runs zero-sync IEEE-754 `float64` Birgin-Martínez-Raydan PHR Augmented Lagrangian with per-block Two-Loop L-BFGS and exact all-pairs `float64` SAT verification.
- **`close_certify` (CPU):** Polishes Stage-2 survivors to strict zero-overlap precision using a sparse Mehrotra predictor-corrector box LP solver, elastic 4-corner SQP, and sparse 4-corner second-order correction, followed by 106-bit interval-padded certification.

---

## Building

### 1. Native C++17 / CUDA / Metal Worker (`native/`)

Requires CMake $\ge 3.22$, a C++17 compiler (GCC, Clang, or MSVC 2022), Ninja (recommended), and either CUDA Toolkit $12.x$ on Linux/Windows or Apple Metal on macOS Apple Silicon for GPU stages (persistent WebSocket transport uses CMake-bundled static `libcurl` with native Schannel TLS on Windows and OpenSSL on Linux/macOS).

**macOS (Apple Silicon Metal — Stage 1 FP32 + Stage 2 strict-IEEE `df64` compute shaders):**

```bash
cmake -S native -B native/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build native/build -j
ctest --test-dir native/build --output-on-failure
```

Open `native/build/FamilyForge Worker.app`, enter the server URL and your worker token, and click **Start**. The app saves the token in Keychain for that server. Use `open -a "$PWD/native/build/FamilyForge Worker.app" --args --autostart` to start accepting jobs after sign-in.

Release builds check GitHub before signing in and require **Update** when a newer macOS package is available. The update verifies the archive, replaces the app and any worker executable beside it, and relaunches. Local CMake builds have build number 0 and check GitHub without enforcing the release gate.

**Linux (CUDA):**

```bash
cmake -S native -B native/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89"
cmake --build native/build -j
ctest --test-dir native/build --output-on-failure
```

**Windows (VS 2022 x64 Developer Command Prompt):**

```bat
cmake -S native -B native\build -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89"
cmake --build native\build -j 4
ctest --test-dir native\build --output-on-failure
```

**CPU-only build (no CUDA Toolkit or Metal GPU required):**

```bash
cmake -S native -B native/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFF_ENABLE_CUDA=OFF -DFF_ENABLE_METAL=OFF
cmake --build native/build -j
```

### 2. Go v3 Coordinator (`server/`)

Requires Go $\ge 1.22$:

```bash
cd server
go test ./...
go build -o familyforge-server .
```

---

## Running

### Start the Server

```bash
export FAMILYFORGE_SHARED_TOKEN="<your-shared-token>"
./server/familyforge-server -listen 0.0.0.0:18379 -data-dir ./forge_data
```

### Run the Native Worker

`familyforge_v3_native` is a drop-in CLI compatible with the v3 server:

```bash
export FAMILYFORGE_URL="http://127.0.0.1:18379"
export FAMILYFORGE_TOKEN="<your-shared-token>"

# Hybrid GPU + multi-thread CPU worker (auto-detects CUDA profile & CPU cores)
./native/build/familyforge_v3_native \
  --role hybrid \
  --cpu-workers 16 \
  --checkpoint-dir ./forge_ckpt

# Dedicated GPU squeeze worker or CPU-only search/close worker
./native/build/familyforge_v3_native --role gpu --checkpoint-dir ./forge_ckpt
./native/build/familyforge_v3_native --role cpu --cpu-workers 16 --checkpoint-dir ./forge_ckpt

# Native Windows GUI (DPAPI-encrypted token login, live score/stats/recent targets, live CPU threads slider, Start/Stop)
# Accepts all CLI worker flags (CLI args override saved settings; --cpu-workers sets initial slider position; --autostart starts running immediately)
.\native\build\familyforge_v3_gui.exe --role hybrid --cpu-workers 16 --autostart
# or from console build:
.\native\build\familyforge_v3_native.exe --ui --role hybrid --autostart
```

Pass `--merged-csv /path/to/baseline.csv` if you have a local baseline table (`id,n,square_id,x,y,angle`) for automatic target anomaly seeding and strict-improvement comparisons.

---

## Worker sync and offline mode

Updated native and Python workers automatically negotiate scoped sync with the coordinator. Best scores and baseline changes reach all workers. Detailed closure updates cover up to 32 recently used sizes and expire from the subscription after two minutes without a lease. Older installations keep the previous sync protocol.

**Windows and macOS GUI** — Offline mode is automatic. Sign in with a named worker token and start the worker while online. Once the dashboard shows **Offline cache ready**, it can run cached CPU searches during an outage, even after a restart with the same profile. **Stop** pauses new searches. The worker keeps checking for connectivity and uploads saved results automatically. If a network outage prevented the startup release check, the GUI repeats it before accepting new online leases. A rejected token or a failed release verification still blocks startup.

**Command line** — To enable offline work, use a named worker token in `FAMILYFORGE_TOKEN` and set `FAMILYFORGE_URL`. **Run with `--offline` while connected first.** Choose one of these commands and reuse the same worker ID, token, server URL and checkpoint directory on each start.

```sh
./native/build/familyforge_v3_native --role cpu --worker-id desk-1 --checkpoint-dir ./forge_ckpt --offline
python -m familyforge.worker --role cpu --worker-id desk-1 --checkpoint-dir ./forge_ckpt --offline
```

1. Wait for `[offline] cache warmed`. This requires the updated coordinator and an eligible lease with a verified layout or seed pack. Old checkpoints alone are insufficient. A disconnected start with a cold cache fails.
2. During an outage the worker runs CPU family searches from that parent. The coordinator issues up to eight standby assignments per worker, each valid for 24 hours and producing up to 64 seeds. After these run out the worker waits for connectivity. GPU stages and certification continue to require online leases.
3. The worker saves each finished pack in a local SQLite file under the checkpoint directory. On reconnect it syncs with the coordinator and retries outstanding uploads. A successful upload creates one GPU job, even if the worker missed the first acknowledgement. Expired assignments, conflicting results and assignments from an obsolete baseline are retired. Normal in-flight leases still follow their usual expiration and requeue rules.

Keep the checkpoint directory private and persistent. To disable offline mode on the command line, omit `--offline`. Restart with the flag while online to submit any saved packs. See the [sync design and measurements](docs/worker-sync-plan.md).

---

## Short-lived CPU workers and queue timings

The server requires build 17 or later for new leases. Native releases send the build number in the WebSocket handshake (`X-Worker-Build`) and each lease request (integer `build`). An older worker can finish active jobs and receives an empty lease with `update_required` and `minimum_build`. Relaunch an older GUI to check for updates, or replace the CLI package with the latest verified release. For a local build of an exact release commit, pass its published build number to CMake as `-DFF_WORKER_BUILD=N`. Unversioned builds default to 0.

Use `--role cpu --ephemeral` on short-lived machines. CPU-only workers with IDs starting with `vm-` or containing `-vm-` enable this automatically. The server grants up to 45 seconds and the client renews every quarter of the granted interval. Disconnecting the socket returns its outstanding jobs to the queue. Older VM clients keep their requested lease duration and also return work on disconnect.

CPU slots wait up to three seconds for work. When close jobs arrive, the server wakes eligible waiting workers in rotation. The authenticated admin endpoint `GET /api/v3/stats` exposes `waiting_cpu` (slots), `pipeline` grant counts by stage, and timing totals in milliseconds since server start. Divide `total_ms` by `samples` for the mean. The lease duration metric includes deliberate waiting. The scheduler metric includes expiration checks. Refine queue age is sampled per layout at grant.

The native CPU worker can receive close layouts or new family parents with the lease. It sends the seed pack and any direct results together, or sends the closed layouts with the close report. Each slot can request its next lease while waiting for the server to acknowledge the report. Close jobs with strict wins keep their separate upload and early win submission. Older servers and workers continue to use individual blob requests.

Top-level client timings cover close jobs. `pipeline.family_search` covers seed production, with parent gathering counted as download time. The lease timer measures the remaining wait for work and any attached inputs. Separate transfers count toward download and upload time. Bundled uploads count toward report latency, which arrives with the next successful job on the same CPU slot. Idle time covers previous empty polls and retries. See [CPU replay instructions](ops/gpu-pipeline.md#cpu-replay).

## GPU upload timing

The C++ worker can prepare two GPU jobs ahead and run three reports in the background. CUDA and Metal workers request input layouts with each lease and send ranked survivors in one report. This takes two WebSocket requests per job when the lease includes all inputs. Both ends check layout hashes. Older servers and workers keep using separate blob requests with up to four concurrent uploads per report. See [GPU pipeline checks](ops/gpu-pipeline.md) for protocol details and an offline replay.

Set `FAMILYFORGE_GPU_TRACE` to a writable CSV path before starting the worker to record the first five minutes of each GPU loop. Use a fresh path per run. The trace omits layout contents and credentials. Times are in seconds, with `epoch` relative to loop startup.

- `fetch` measures the foreground wait for the next lease and inputs.
- `setup`, `relax` and `post` cover host preparation, GPU relaxation including transfers, and survivor selection and checkpointing.
- `wait` includes waiting for a free report slot and any Windows GPU pacing delay.
- `upload` covers preparing the layouts plus any separate uploads. For bundled reports, `report` includes compression and transmission of the layouts. Both run in the background and can overlap the next job.

## Offline GPU Stage 1 benchmark

Run the same synthetic pack on CUDA or Metal without a coordinator. The arguments
are the batch size, the number of timed repetitions and one or more square counts.

```sh
cmake --build native/build --target ff_stage1_bench
native/build/ff_stage1_bench 768 5 39 147 334 730 997
```

Each size gets one warmup. Compare median `stage_ms` for GPU relaxation and
`wall_ms` for the entire call including ranking and verification. The digest
covers the selected layouts, input indices, side lengths and gaps in rank order.
Compare digests using the same device and toolchain. Metal can visit neighbors in
different orders above 64 squares, so its digests can vary between identical runs.
Use the [loopback replay](ops/gpu-pipeline.md#offline-comparison) to include
worker scheduling, transfers and reporting.

## Offline CPU family search benchmark

After configuring CMake, run the synthetic benchmark from the repository root.
It uses fixed seeds, requires no baseline CSV or server, and reports the median
of five timed runs after a warmup for each operation at n = 39, 147 and 503.

```sh
cmake --build native/build --target ff_search_bench
native/build/ff_search_bench
```

The crop case selects n squares from n + 1. Each full search requests a
64-layout pack. Compare the output digests on the same toolchain to check
that the ordered FP64 layouts and basin fingerprints match across builds.

## Offline CPU closer benchmark

The closer orders the normal equations by minimum degree and reuses their sparse Cholesky pattern throughout each LP. The predictor and corrector share one numeric factor per iteration. A failed pivot triggers one retry with a relative diagonal shift of 1e-12 before falling back to matrix-free Jacobi-PCG.

Run the optional benchmark from the repository root after configuring CMake. Supply your own baseline table and select the packing sizes to test.

```sh
cmake --build native/build --target ff_close_bench
native/build/ff_close_bench baseline.csv native/build/open 1.001 39 147 503 997
native/build/ff_close_bench baseline.csv native/build/tight 0.996 147 503 997
```

The third argument scales the centers of a centered packing. The benchmark uses the default 32-second close budget, reports separate solve and certification times, and writes a CSV for every certified layout, including non-winners. It runs without a server or GPU.

## Native C++/CUDA vs Python/PyTorch Benchmarks

These measurements predate the sparse Cholesky update. The comparison used matched parameters (`n`, batch size `B`, step counts, and RNG seed) on a desktop Ryzen 9 9950X + NVIDIA RTX 4070 SUPER (12 GB, `sm_89`), comparing `familyforge_v3_native` against the Python/PyTorch worker (with BF16 enabled on PyTorch Stage 1):

| Stage / Workload | Python / PyTorch | Native C++17 / CUDA | Speedup |
| :--- | ---: | ---: | ---: |
| Startup baseline parse (`n = 1..1000`) | `1,007.0 ms` | **`319.1 ms`** | **`3.2x`** |
| CPU `family_search`: `dual_axis_konig` (`n=147`, 64 seeds) | `2,806.1 ms` | **`142.6 ms`** | **`19.7x`** |
| CPU `family_search`: `soft_triple_konig` (`n=147`, 64 seeds) | `6,945.0 ms` | **`1,159.1 ms`** | **`6.0x`** |
| GPU `squeeze_broad` Stage 1 (`n=147`, `B=1024`, 280 steps) | `2,674.5 ms` (`383/s`) | **`53.5 ms` (`19,135/s`)** | **`50.0x`** |
| GPU `squeeze_refine` Stage 2 FP64 (`n=147`, `B=64`, `6x24` ALM+L-BFGS) | `799.0 ms` (`80/s`) | **`131.6 ms` (`486/s`)** | **`6.1x`** |
| CPU `close_certify`: exact closer (`n=26`) | `390.5 ms` | **`23.4 ms`** | **`16.7x`** |
| CPU `close_certify`: exact closer (`n=39`) | `584.8 ms` | **`47.9 ms`** | **`12.2x`** |
| CPU `close_certify`: exact closer (`n=147`, vs C++ HiGHS) | `4,287.5 ms` | **`4,460.7 ms`** | **`~1.0x`** |

*(On an idle RTX 4070 SUPER without concurrent GPU load, fused shared-memory CUDA Stage 1 reaches `31,000+` layouts/s at `n=147` and `84,000+` layouts/s at `n=39`, while keeping all CPU worker threads in a single ~840 MB GIL-free process.)*

## Blob storage maintenance

The server sweeps unused content-addressed blobs every six hours by default.
Configure `-blob-gc-interval` (`0` disables automatic sweeps) and
`-blob-gc-grace` (positive duration, default `1h`). An administrator can
POST `/api/v3/admin/blobs/gc` with their Bearer token to run the same sweep
and receive scanned, retained, deleted and freed-byte counts. Worker-only
tokens cannot run GC. Overlapping sweeps are rejected.

GC retains hashes from every current snapshot field, temporary worker blob
grants, and the persisted snapshot, both recovery WALs and legacy v2 state.
Corrupt recovery metadata aborts marking before anything is deleted. Newly
uploaded, deduplicated or reused blobs receive a fresh grace period. Marking
is synchronized with validation-to-commit transactions; touches and deletes
are serialized. Deleted pages are reused, so freed bytes measure logical payload.
Successful per-worker upload counts since startup appear in authenticated
v3 stats as `blob_uploads_since_start`.

Metadata, recovery logs and certified CSVs remain in `-data-dir`. The Docker
deployment requires the named `familyforge-blobs` volume for SQLite and its
WAL. See [migration, scheduled export and recovery](ops/README.md) before
upgrading. Never run offline GC against a running server.
