"""Offline CUDA pipeline replay (requires aiohttp). Pass one or more CLI binaries in run order."""
import argparse
import asyncio
import csv
import gzip
import hashlib
import json
import math
import os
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
    issued = 0
    for i in range(args.jobs):
        n = args.n
        side = math.ceil(math.sqrt(n))
        refine = args.refine_every and (i + 1) % args.refine_every == 0
        layout = b"".join(struct.pack("<ddd" if refine else "<fff",
                                     j % side - (side - 1)/2, j // side - (side - 1)/2, 0)
                          for j in range(n))
        key = digest(layout)
        fixtures[key] = layout
        job = dict(n=n, main_L=side, family="mixed_all", seed=101+i,
                   stage="squeeze_refine" if refine else "squeeze_broad")
        if refine:
            job.update(input_items=[dict(blob_hash=key, L=side)] * 24)
        else:
            job.update(batch_size=args.batch, seed_blob_hash=key, seed_count=1)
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
            return dict(job=jobs[i], lease_id=str(i), best_L=jobs[i]["main_L"],
                        elites=[], neighbor_elites=[], closed_basins=[], lease_ttl_sec=600)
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
        if path == "/api/v3/report":
            obj = json.loads(body)
            i = int(obj["lease_id"])
            if i in reports or not obj["complete"] or obj["stage"] != jobs[i]["stage"]:
                raise ValueError("invalid or duplicate report")
            if any(c["blob_hash"] not in uploads for c in obj["candidates"]):
                raise ValueError("report before upload")
            reports[i] = obj
            return {}
        raise ValueError(path)

    errors = []

    async def connect(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)

        async def reply(data):
            header, body = data.split(b"\n", 1)
            meta = json.loads(header)
            try:
                await asyncio.sleep(args.delay_ms / 1000)
                if meta["path"].startswith("/api/v3/sync"):
                    await asyncio.sleep(0.1)
                out = respond(meta["path"], body)
                status = 200
            except Exception as exc:
                errors.append(str(exc))
                status, out = 400, {}
            head = json.dumps(dict(id=meta["id"], status=status, gzip=False)).encode()
            try:
                await ws.send_bytes(head + b"\n" + (out if isinstance(out, bytes) else json.dumps(out).encode()))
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
            proc = await asyncio.create_subprocess_exec(
                str(binary.resolve()), "--server-url", f"http://127.0.0.1:{port}",
                "--worker-id", "offline", "--device", "cuda", "--role", "gpu",
                "--cpu-workers", "0", "--checkpoint-dir", tmp, "--max-jobs", str(args.jobs),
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
                          candidates=sum(map(len, candidates)), uploads=len(uploads),
                          fingerprint=digest(json.dumps(candidates, sort_keys=True).encode()))), flush=True)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", nargs="+", type=Path)
    parser.add_argument("--jobs", type=int, default=32)
    parser.add_argument("--n", type=int, default=334)
    parser.add_argument("--batch", type=int, default=0, help="0 selects device default")
    parser.add_argument("--delay-ms", type=float, default=35, help="simulated RTT per WS request")
    parser.add_argument("--refine-every", type=int, default=0)
    args = parser.parse_args()
    if not 1 <= args.n <= 1000 or args.jobs < 1 or min(args.batch, args.delay_ms, args.refine_every) < 0:
        parser.error("use 1..1000 for N, positive jobs and nonnegative batch, delay and refine interval")
    for binary in args.binaries:
        await run(binary, args)


if __name__ == "__main__":
    asyncio.run(main())
