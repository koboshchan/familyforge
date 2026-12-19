"""Pandas transport + public-format parser, common byte-stable report serializer.

Native geometry does not call Python geometry. pandas is deliberately retained:
a separately approximated CSV/type-inference parser cannot promise pandas parity.
"""
import csv, io, sys, json, struct, subprocess, pathlib, hashlib, time, platform
import importlib.util
import pandas as pd
import mpmath as mp
import _official_metric as metric

ROOT=pathlib.Path(__file__).resolve().parent
COLUMNS=["id","n","square_id","x","y","angle"]
# Exact existing official final.csv envelope parser, not a new permissive parser.


def parse_text(text):
    reader=csv.DictReader(io.StringIO(text))
    if reader.fieldnames != ["id","x","y","deg"]:
        if not set(COLUMNS).issubset(reader.fieldnames or []):
            raise ValueError("Expected id,x,y,deg or legacy incumbent schema")
        return metric._parse_submission_csv(text)
    import format_check as structure
    structure.validate(text)
    groups={}
    with mp.workdps(95):
        for row in reader:
            if None in row or any(row[k] is None for k in ("id","x","y","deg")):
                raise ValueError("Malformed CSV")
            parts=row["id"].split("_")
            if len(parts)!=2 or not all(p.isdigit() for p in parts):
                raise ValueError("Malformed square id")
            n,sid=map(int,parts)
            if not 1<=n<=1000: raise ValueError("n outside 1..1000")
            values={k:row[k][1:] if row[k].startswith("s") else row[k] for k in ("x","y","deg")}
            if not all(mp.isfinite(mp.mpf(v)) for v in values.values()):raise ValueError("Nonfinite coordinate")
            angle=mp.nstr(mp.mpf(values["deg"])*mp.pi/180,75)
            groups.setdefault(n,[]).append(dict(square_id=sid,x=values["x"],y=values["y"],angle=angle))
    for n,rows in groups.items():
        error=metric._validate_puzzle(n,rows)
        if error:raise ValueError(error)
    return groups

def load(path,mode):
    text=pathlib.Path(path).read_text()
    if mode=="pandas":text=pd.read_csv(io.StringIO(text)).to_csv(index=False)
    return parse_text(text)

def signature(n,rows):
    return str(n)+":"+hashlib.sha256(json.dumps([(str(r["square_id"]),r["x"],r["y"],r["angle"]) for r in rows],separators=(",",":")).encode()).hexdigest()

def native(tasks,threads=3,executable=None):
    chunks=[struct.pack("<I",len(tasks))]
    for n,rows in tasks:
        chunks.append(struct.pack("<II",n,len(rows)))
        for r in rows:
            for k in ("square_id","x","y","angle"):
                b=str(r[k]).encode();chunks.extend((struct.pack("<I",len(b)),b))
    p=subprocess.run([str(executable or ROOT/"checker"),str(threads)],input=b"".join(chunks),capture_output=True,check=True)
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

def report_bytes(results):
    # Stable n-order and Python left-to-right addition, never threaded reduction.
    results=sorted(results,key=lambda r:r[0])
    report={"score":sum(r[1] for r in results),"accepted":sum(r[3]=="ok" for r in results),
            "missing":sum(r[3]=="missing from submission" for r in results),
            "rejected":[r for r in results if r[3] not in ("ok","missing from submission")],
            "results":results}
    return (json.dumps(report,ensure_ascii=True,indent=2)+"\n").encode()

def details_bytes(results):
    out=io.StringIO(newline="");w=csv.writer(out);w.writerow(["n","L"])
    vals={r[0]:r[2] for r in results if r[2] is not None}
    for n in range(1,1001):w.writerow([n,vals.get(n,"0."+"0"*50)])
    return out.getvalue().encode()

def full_results(groups,lookup):
    return [lookup[n] if n in groups else [n,metric.infeasible_score(n),None,"missing from submission"] for n in range(1,1001)]

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("csv");ap.add_argument("--mode",choices=["literal","pandas"],default="literal");ap.add_argument("--backend",choices=["native","python"],default="native");ap.add_argument("--threads",type=int,default=3);ap.add_argument("--output",required=True);args=ap.parse_args()
    groups=load(args.csv,args.mode);tasks=list(sorted(groups.items()))
    if args.backend=="native":results=native(tasks,args.threads)
    else:
        import multiprocessing
        with multiprocessing.Pool(args.threads) as pool:results=pool.map(metric._evaluate_puzzle_worker,tasks)
    results=full_results(groups,dict(zip(sorted(groups),results)))
    out=pathlib.Path(args.output);out.write_bytes(report_bytes(results));out.with_suffix(".details.csv").write_bytes(details_bytes(results))
