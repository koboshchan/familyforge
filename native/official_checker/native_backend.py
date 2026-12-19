"""Native local geometry. Explicit --python keeps the original official path.
No automatic fallback, disk cache writes, or changes to the official metric.
"""
import io,struct,subprocess,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parent
def native(tasks,threads=3,executable=None):
    chunks=[struct.pack("<I",len(tasks))]
    for n,rows in tasks:
        chunks.append(struct.pack("<II",n,len(rows)))
        for r in rows:
            for k in ("square_id","x","y","angle"):
                b=str(r[k]).encode();chunks.extend((struct.pack("<I",len(b)),b))
    p=subprocess.run([str(executable or ROOT/"checker"),str(threads)],input=b"".join(chunks),capture_output=True,check=True,timeout=1800)
    b=io.BytesIO(p.stdout)
    def u():return struct.unpack("<I",b.read(4))[0]
    def s():return b.read(u()).decode()
    count=u();assert count==len(tasks)
    out=[]
    for _ in range(count):
        n=u();score=struct.unpack("<d",b.read(8))[0];L=s();reason=s()
        out.append([n,score,L or None,reason])
    assert not b.read()
    return out

def use_python():
    return "--python" in sys.argv

def evaluate_many(tasks, metric, threads=4):
    tasks=list(tasks)
    if use_python():
        return [metric._evaluate_puzzle_worker(t) for t in tasks]
    return [tuple(r) for r in native(tasks,threads)]

def evaluate(n, rows, metric):
    return evaluate_many([(n,rows)],metric,1)[0]

def parallel(puzzles, ns, metric):
    tasks=[(n,rows) for n,rows in sorted(puzzles.items()) if n in ns]
    results=evaluate_many(tasks,metric)
    seen={r[0] for r in results}
    results.extend((n,metric.infeasible_score(n),None,"missing from submission")
                   for n in ns if n not in seen)
    results.sort(key=lambda r:r[0])
    return sum(r[1] for r in results),results
