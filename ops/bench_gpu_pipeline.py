"""Offline CPU, CUDA or Metal pipeline replay (requires aiohttp). Pass CLI binaries in run order."""
import argparse
import asyncio
import csv
import gzip
import hashlib
import json
import math
import os
import random
from pathlib import Path
import statistics
import struct
import tempfile
from urllib.parse import parse_qs, urlsplit

from aiohttp import web


def digest(data):
    return hashlib.sha256(data).hexdigest()


async def run(binary, args):
    fixtures, jobs, reports, uploads = {}, [], {}, set()
    cpu = args.cpu_stage
    parents = []
    issued = 0
    started = finished = None
    calls = wire_bytes = 0
    rng = random.Random(1029)
    for i in range(args.jobs):
        n = args.n
        side = math.ceil(math.sqrt(n))
        refine = args.refine_every and (i + 1) % args.refine_every == 0
        def jitter():
            return rng.uniform(-0.001, 0.001) if args.varied else 0

        def make_layout():
            return b"".join(struct.pack("<ddd" if cpu or refine else "<fff",
                                        j % side - (side - 1)/2 + jitter(),
                                        j // side - (side - 1)/2 + jitter(), jitter())
                            for j in range(n))

        def store(data):
            key = digest(data)
            fixtures[key] = data
            return key
        job = dict(n=n, main_L=side, family="mixed_all", seed=101+i,
                   stage="squeeze_refine" if refine else "squeeze_broad")
        if cpu == "family_search":
            job.update(stage=cpu, family="motif_step_surgical", batch_size=args.batch or 64)
            if not parents:
                parents.append(dict(n=n, L=side, blob_hash=store(make_layout())))
        elif cpu == "close_certify":
            job.update(stage=cpu, input_items=[dict(blob_hash=store(make_layout()), L=side)
                                                for _ in range(1 if n >= 500 else 2)])
        elif refine:
            job.update(input_items=[dict(blob_hash=store(make_layout()), L=side) for _ in range(24)])
        else:
            count = 64 if args.varied else 1
            pack = b"".join(make_layout() for _ in range(count))
            job.update(batch_size=args.batch, seed_blob_hash=store(pack), seed_count=count)
        jobs.append(job)

    def respond(path, body):
        nonlocal issued
        url = urlsplit(path)
        if path == "/health":
            return b"ok"
        if path == "/api/v3/worker/session":
            return dict(role="worker")
        if url.path == "/api/v3/sync":
            return dict(events=[])
        if path == "/api/v3/lease":
            i = issued
            if i == len(jobs):
                return {}
            issued += 1
            lease = dict(job=jobs[i], lease_id=str(i), best_L=jobs[i]["main_L"],
                         elites=parents, neighbor_elites=[], closed_basins=[], lease_ttl_sec=600)
            flag = "cpu_bundle" if cpu else "gpu_bundle"
            if not args.legacy and json.loads(body).get(flag):
                lease[flag] = True
                job = jobs[i]
                if cpu == "family_search":
                    if i:
                        return lease
                    lease["parent_indices"] = [0]
                    pack = fixtures[parents[0]["blob_hash"]]
                elif "input_items" in job:
                    pack = b"".join(fixtures[it["blob_hash"]] for it in job["input_items"])
                else:
                    pack = fixtures[job["seed_blob_hash"]]
                return json.dumps(lease).encode() + b"\n" + pack
            return lease
        if path.startswith("/api/v3/blobs/"):
            return fixtures[path.rsplit("/", 1)[1]]
        if url.path == "/api/v3/blobs":
            query = parse_qs(url.query)
            data = gzip.decompress(body) if query["encoding"] == ["gzip"] else body
            key = digest(data)
            if query["sha256"] != [key]:
                raise ValueError("upload digest mismatch")
            uploads.add(key)
            return dict(blob_hash=key)
        if path == "/api/v3/candidates":
            if any(c["blob_hash"] not in uploads for c in json.loads(body)["candidates"]):
                raise ValueError("stream before upload")
            return {}
        if path == ("/api/v3/cpu-report" if cpu else "/api/v3/gpu-report") and not args.legacy:
            if body.startswith(b"\x1f\x8b"):
                body = gzip.decompress(body)
            body, pack = body.split(b"\n", 1)
            obj = json.loads(body)
            if cpu == "family_search":
                size = args.n * 12 * obj["seed_count"]
                if not size or len(pack) < size or digest(pack[:size]) != obj["seed_blob_hash"]:
                    raise ValueError("seed pack mismatch")
                uploads.add(obj["seed_blob_hash"])
                pack = pack[size:]
            stride = args.n * 24
            hashes = [digest(pack[j:j+stride]) for j in range(0, len(pack), stride)]
            if len(pack) % stride or hashes != [c["blob_hash"] for c in obj["candidates"]]:
                raise ValueError("invalid bundled survivors")
            uploads.update(hashes)
            path = "/api/v3/report"
        if path == "/api/v3/report":
            obj = json.loads(body)
            i = int(obj["lease_id"])
            if i in reports or not obj["complete"] or obj["stage"] != jobs[i]["stage"]:
                raise ValueError("invalid or duplicate report")
            if any(c["blob_hash"] not in uploads for c in obj["candidates"]):
                raise ValueError("report before upload")
            if cpu == "family_search" and obj["seed_blob_hash"] not in uploads:
                raise ValueError("report before seed upload")
            reports[i] = obj
            return {}
        raise ValueError(path)

    errors = []

    async def connect(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)

        async def reply(data):
            nonlocal calls, wire_bytes, started, finished
            header, body = data.split(b"\n", 1)
            meta = json.loads(header)
            if meta["path"] == "/api/v3/lease" and started is None:
                started = asyncio.get_running_loop().time()
            try:
                await asyncio.sleep(args.delay_ms / 1000)
                if meta["path"].startswith("/api/v3/sync"):
                    await asyncio.sleep(0.1)
                out = respond(meta["path"], body)
                status = 200
            except Exception as exc:
                errors.append(str(exc))
                status, out = 400, {}
            out = out if isinstance(out, bytes) else json.dumps(out).encode()
            compressed = False
            blob = meta["path"].startswith("/api/v3/blobs/")
            if (blob and len(out) >= 512) or (not args.legacy and request.headers.get("X-Worker-Gzip") and len(out) >= 1024):
                gz = gzip.compress(out, compresslevel=1)
                if len(gz) < len(out):
                    out, compressed = gz, True
            head = json.dumps(dict(id=meta["id"], status=status, gzip=compressed)).encode()
            if meta["path"].startswith(("/api/v3/lease", "/api/v3/blobs", "/api/v3/report", "/api/v3/gpu-report",
                                         "/api/v3/cpu-report", "/api/v3/candidates")):
                calls += 1
                wire_bytes += len(data) + len(head) + 1 + len(out)
            try:
                await ws.send_bytes(head + b"\n" + out)
                if len(reports) == args.jobs and finished is None:
                    finished = asyncio.get_running_loop().time()
            except ConnectionResetError:
                if not meta["path"].startswith("/api/v3/sync"):
                    errors.append("connection lost during replay")

        tasks = set()
        async for msg in ws:
            task = asyncio.create_task(reply(msg.data))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        await asyncio.gather(*tasks)
        return ws

    app = web.Application()
    app.router.add_get("/api/v3/ws", connect)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        port = runner.addresses[0][1]
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.csv"
            options = (["--device", "cpu", "--role", cpu, "--cpu-workers", str(args.workers),
                        "--cpu-close-budget", str(args.close_budget)] if cpu else
                       ["--device", "cuda", "--role", "gpu", "--cpu-workers", "0"])
            proc = await asyncio.create_subprocess_exec(
                str(binary.resolve()), "--server-url", f"http://127.0.0.1:{port}",
                "--worker-id", "offline", *options, "--checkpoint-dir", tmp, "--max-jobs", str(args.jobs),
                "--no-auto-wave", "--no-seed-targets", cwd=tmp,
                env=dict(os.environ, FAMILYFORGE_GPU_TRACE=str(trace), FAMILYFORGE_TOKEN="offline"),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            try:
                log, _ = await asyncio.wait_for(proc.communicate(), 240)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            if proc.returncode or errors or len(reports) != args.jobs:
                raise RuntimeError((proc.returncode, errors, log.decode(errors="replace")[-1500:]))
            if cpu:
                ordered = [reports[i] for i in range(args.jobs)]
                results = [(r.get("seed_blob_hash"), r["candidates"]) for r in ordered]
                print(json.dumps(dict(binary=str(binary), stage=cpu, jobs=args.jobs, n=args.n, workers=args.workers,
                                      delay_ms=args.delay_ms, elapsed=finished-started, calls=calls,
                                      message_bytes=wire_bytes, candidates=sum(len(r["candidates"]) for r in ordered),
                                      fingerprint=digest(json.dumps(results, sort_keys=True).encode()))), flush=True)
                return
            rows = list(csv.DictReader(trace.read_text().splitlines()))
    finally:
        await runner.cleanup()
    if len(rows) != args.jobs or any(r["ok"] != "1" for r in rows):
        raise ValueError("incomplete trace")
    # Measure through the final report including queue drain. Completion can be out of order.
    elapsed = max(sum(float(r[k]) for k in ("epoch", "loop", "upload", "report")) for r in rows)
    attempts = sum(int(r["batch"]) for r in rows)
    candidates = [reports[i]["candidates"] for i in range(args.jobs)]
    print(json.dumps(dict(binary=str(binary), delay_ms=args.delay_ms, n=args.n, batch=args.batch,
                          jobs=args.jobs, layouts=attempts, elapsed=elapsed, rate=attempts/elapsed,
                          relax_ms=statistics.median(float(r["relax"]) for r in rows)*1000,
                          wait_ms=sum(float(r["wait"]) for r in rows)*1000/len(rows),
                          candidates=sum(map(len, candidates)), uploads=len(uploads), calls=calls, message_bytes=wire_bytes,
                          fingerprint=digest(json.dumps(candidates, sort_keys=True).encode()))), flush=True)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", nargs="+", type=Path)
    parser.add_argument("--jobs", type=int, default=32)
    parser.add_argument("--n", type=int, default=334)
    parser.add_argument("--batch", type=int, default=0, help="0 selects device default")
    parser.add_argument("--delay-ms", type=float, default=35, help="simulated RTT per WS request")
    parser.add_argument("--refine-every", type=int, default=0)
    parser.add_argument("--cpu-stage", choices=("family_search", "close_certify"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--close-budget", type=float, default=0, help="CPU solver budget in seconds, 0 isolates transport")
    parser.add_argument("--legacy", action="store_true", help="simulate a server without worker bundles")
    parser.add_argument("--varied", action="store_true", help="use 64 perturbed seeds and distinct refine layouts")
    args = parser.parse_args()
    if not 1 <= args.n <= 1000 or args.jobs < 1 or min(args.batch, args.delay_ms, args.refine_every) < 0:
        parser.error("use 1..1000 for N, positive jobs and nonnegative batch, delay and refine interval")
    if args.workers < 1 or args.close_budget < 0:
        parser.error("use positive workers and nonnegative close budget")
    for binary in args.binaries:
        await run(binary, args)


if __name__ == "__main__":
    asyncio.run(main())
