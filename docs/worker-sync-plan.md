# Worker sync update

Follow-up to [PR #4](https://github.com/koboshchan/familyforge/pull/4), measured against `4ba7b6d`. The goal is for workers processing the same layout size to agree on which basins are closed, while spending less bandwidth and coordinator time on unrelated work.

## Implementation and validation

The coordinator and both clients use version 2 of the compact worker feed. Clients send `watch` as a list of size and sequence pairs. Every reply identifies the sizes it covers. Missing history triggers an exact replacement, including an empty list when a size has no closed basins. The global sequence advances only on sync. Leases carry independent hints and close jobs receive exact checks for their own inputs.

Per-size cursors allow a newly leased size to catch up even if an older poll for other sizes finishes first. The coordinator also tracks baseline changes and resets the stream epoch at startup. A lease response from another epoch or an older revision cannot overwrite newer state. Pending local closures expire with their report. The coordinator sends individual eviction events for small prunes and replaces a whole size after more than 64 evictions.

Ordinary closures share a 5 ms batching timer. Reopenings, best scores, elite changes, wins and baseline changes wake readers immediately. The coordinator caches immutable closure lists for up to 64 sizes and up to 32 encoded worker responses of at most 256 KiB each. Authenticated workers alone use this cache. The ordered admin feed is unchanged.

### Reproducing the traffic measurements

Run `go test -run 'TestSyncTraffic|TestScopedBatchWindows' -v -count=1 .` from `server/`. The test uses four bursts of 256 closures, 2, 8 and 32 clients, gzip-enabled worker dispatch and one active size per client. These are request path and response body bytes, excluding leases, transport framing and initial state. The 32-client run produced the following sample.

| Sizes | Previous compact feed | Scoped feed | Change |
| --- | ---: | ---: | ---: |
| 1 | 421,992 B | 429,856 B | +1.9% |
| 8 | 423,214 B | 123,520 B | −70.8% |
| 32 | 434,129 B | 52,864 B | −87.8% |

Local P95 publication-to-wakeup times for 0, 5, 10 and 20 ms windows were approximately 0.005, 5.9, 12.9 and 23.2 ms. This measures timer behavior on one host. Fleet bandwidth per completed job and end-to-end P95 under WAN latency still need production measurements. High subscription churn and workers covering all active sizes will reduce the savings.

### Offline behavior

The [GUI and CLI instructions](../README.md#worker-sync-and-offline-mode) describe setup and limits. The coordinator issues separate standby assignments during eligible leases. A standby assignment is excluded from live queue counts. Its existing job ID becomes the downstream GPU job ID on receipt of a verified pack. The coordinator checks worker identity, token, baseline, expiration, shape, finite coordinates and checksum. It flushes a durable log record before acknowledging the transition. Retrying the same bytes returns the original success while the receipt exists. Pruned receipts cannot create new work.

For end-to-end testing, set `FF_TEST_CPU_WORKER` to the native CLI, `FF_TEST_GPU_WORKER` to a CUDA or Metal CLI, `FF_TEST_GUI_PROBE` to the native `ff_native_core_tests` executable, and `FF_TEST_PYTHON` to a Python interpreter with the project dependencies. Run `go test -race -count=1 ./...` in `server/`. Restart tests take the coordinator offline on loopback, check that an empty cache refuses to start, then restore the same endpoint after seeing a saved pack.

## Original design and baseline

The following observations and acceptance targets describe the starting point on PR #4.

## Where sync falls short

- The coordinator [samples closed basins](../server/handlers_v3.go) by iterating a Go map until it hits the limit, then sorting the sample. A [full worker refresh](../server/worker_sync.go) takes at most 64 per size. A lease can carry another sample of 160. Clients at the same sequence can start with different answers.
- [Pruning](../server/store.go) removes basins from the coordinator without telling the mirrors. Native and Python workers also mark local results closed before the coordinator acknowledges them. A rejected report can leave a worker skipping useful work.
- [Native lease handling](../native/src/v3_client.cpp) applies baseline, best score and parent changes before checking whether the lease is stale. The sequence alone cannot distinguish a delayed reply from a previous server instance.
- A global event wakes all long polls. The coordinator copies and folds events for each reader. The native CPU and GPU already share a sync loop. Python still copies a set when screening GPU results and starts CPU downloads without checking for a new closure.

## Measurements

I ran three isolated trials using the Go worker handler with gzip negotiation. Each trial had 32 sizes with 1,024 closed basins per size and 20-character native-style identifiers. Two fresh workers read the same unchanged coordinator.

| Measurement | Result |
| --- | ---: |
| Compressed startup response per worker | 25,550–25,594 bytes |
| Closed basins returned per worker | 2,048 of 32,768 |
| Shared entries in those two samples | 78, 162 and 202 of 2,048 |

I also modeled 256 distinct closures distributed evenly over the 32 sizes with the existing delta encoder and 1 KiB compression threshold.

| Delivery pattern | Total response body bytes |
| --- | ---: |
| All sizes, one closure per response | 29,844 |
| All sizes, four per response | 13,414 |
| All sizes, sixteen per response | 9,306 |
| Only two active sizes, sixteen source events per batch | 1,181 |

These are synthetic payload comparisons. The last row omits empty replies. Request headers, connection overhead, subscription changes, snapshots and timeouts are excluded. Existing long polls already combine some bursts. Measure actual bytes per completed job before choosing defaults.

## 1. Make the server authoritative

Start here. These fixes can ship independently of traffic filtering.

- Put the coordinator epoch and baseline generation on leases, reports and sync responses. Check both before changing any mirrored field. Keep a per-size revision for lease hints so a late response cannot undo a newer update for the same size. Only a successful sync advances the global sync cursor.
- Separate pending local reports from confirmed closures. Suppress duplicates locally while a report is in flight. Reconcile on an acknowledged result or matching sync event. Clear pending entries on rejection, expiry or cancellation. If the acknowledgement is lost, refresh the affected size before treating it as closed. A late acknowledgement must respect a newer reopen.
- Send removals for pruned closed basins. Invalidate a size when pruning is too large for an incremental update. Preserve the difference between a reopened basin and a forgotten one for metrics. Keep deduplication and acceptance decisions on the server.
- Give Python the same checked close inputs and live membership checks as native workers. Check before downloads, solver starts and uploads. Keep running solver calls uninterrupted. Test the same layout identifiers and transition sequences in both languages.

**Release gate** — Replay delayed leases, rejected reports, duplicate replies, close → reopen → close, pruning, baseline replacement and restart with a lower sequence. No stale message may roll state back or permanently suppress a valid job.

## 2. Sync the sizes a worker uses

Keep the existing authenticated long poll over native WebSockets and Python HTTP. Negotiate a new response version. Keep the current compact and legacy paths available.

1. Keep baseline changes, best scores and win totals global. Use an absolute win count scoped to the epoch so retries are idempotent. Send detailed basin changes for sizes with active or prefetched jobs. Retain recently used sizes briefly to avoid repeated downloads during rapid job changes.
2. On first use, return a complete snapshot of the coordinator's retained closed set for that size and its revision. A close-only job can use the existing exact input check while the snapshot loads. Where possible, attach the snapshot to the first lease to avoid a round trip. Stop sending the repeated 160-entry sample after the worker confirms the revision.
3. Tag each interest change with a generation. A new size always needs a snapshot or a verified revision even if the global cursor has advanced. Capture snapshot contents and sequence together under the state lock. Encode after unlocking. Apply the snapshot atomically and then apply newer changes. A delayed response for an old subscription cannot replace it.
4. Use the existing bounded event history for replay. On gaps, stale revisions or invalidation, refresh the affected sizes. On coordinator restart or baseline replacement, refresh global state and active sizes. Evict idle sets under a memory budget. A missing or incomplete set means unknown.
5. Reuse compressed snapshots by size and revision with a bounded cache. Preserve worker redaction and token checks. Never include parent blobs or worker identities in the shared response.

**Tradeoff** — An exact snapshot for many sizes may exceed today's startup cost. Benchmark workers that rotate sizes every lease, along with workers that stay on one or two sizes. Bound snapshot bytes and fall back to exact job input checks when the cache is cold. Do not silently truncate a snapshot labeled complete.

## 3. Reduce wakeups and response work

- Start with one publication per completed report. Fold repeated changes to the same basin in order and route notifications to interested readers. Keep global notifications separate. Share immutable batches across readers without holding the coordinator lock during encoding or writes.
- Compare immediate publication with 5, 10 and 20 ms batching windows for ordinary closures. Flush baseline changes, reopenings, new best scores and certified wins immediately. Cap bytes and wait time. A slow client can resume from its cursor or request a fresh snapshot.
- For unrelated events, keep the poll open and advance its internal scan position. Return the covered sequence on timeout. Never advance a client's acknowledged cursor on a failed write. Use jittered reconnect delays and avoid restarting all clients in lockstep.
- Measure whether WebSocket server push would save meaningful latency after these changes. Add it only if request turnaround is still a measured bottleneck.

## Validation and rollout

Compare each stage against PR #4 using the same event trace and client assignments. Run 2, 8 and 32 clients across 1, 8 and 32 sizes. Include bursty reports, idle periods, rapid size changes, slow clients, dropped acknowledgements, mixed client versions and replay beyond the 4,096-event ring.

| Proposed acceptance criterion | How to check |
| --- | --- |
| Zero divergence at a common revision | Compare exact retained sets and best scores after replay and reconnect |
| At least 50% fewer total sync and lease-context bytes per job in the mixed-size test | Count both directions, including compression, timeouts, snapshots and retries |
| No more than 5% more bytes per job in the single-size test | Include cold start and steady state separately |
| P95 event-to-apply time within one measured round trip plus 25 ms on a healthy link | Use one test harness clock, report urgent events separately |
| No material regression in completed jobs or lease latency | Track jobs per minute, P95 lease wait, duplicate solves, coordinator CPU and memory |

Roll out server support first. Enable the new mode for one native CPU worker and one Python worker, then verify CUDA on the desktop and Metal on the Mac. Expand only after the gates pass. Disabling the capability returns clients to PR #4 compact sync with a fresh snapshot.
