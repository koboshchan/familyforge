import random,copy,json
def generate():
    rng=random.Random(20261218);cases=[]
    def add(name,rows,n=None):cases.append((name,len(rows) if n is None else n,rows))
    for n in [1,2,3,4,5,8,9,16]:
        w=int((n-1)**.5)+1
        grid=[dict(square_id=str(i),x=str(i%w)+".5",y=str(i//w)+".5",angle="0") for i in range(n)]
        add(f"grid-{n}",copy.deepcopy(grid))
        if n>1:
            for eps in ["-1e-5","-1e-9","-1e-20","-1e-49","-1e-60","-1e-90","0","1e-90","1e-60","1e-49","1e-20","1e-9","1e-5"]:
                from decimal import Decimal,localcontext
                with localcontext() as ctx:
                    ctx.prec=110;rows=copy.deepcopy(grid);rows[1]["x"]=str(Decimal(rows[1]["x"])+Decimal(eps))
                add(f"contact-{n}-{eps}",rows)
            rows=copy.deepcopy(grid);rows[1].update(x=rows[0]["x"],y=rows[0]["y"]);add(f"overlap-{n}",rows)
        for key in ["x","y","angle"]:
            for value in ["nan","inf","1+1","", "1e400","0."+"0"*100,"10001","-10001","101","-101"," 0.5 ",".1e-999","-0","1_0","0x1","1e-9999999999"]:
                rows=copy.deepcopy(grid);rows[0][key]=value;add(f"invalid-{n}-{key}-{value}",rows)
        rows=copy.deepcopy(grid);rows[0]["square_id"]="x";add(f"id-invalid-{n}",rows)
        rows=copy.deepcopy(grid);rows[0]["square_id"]="100000";add(f"id-bounds-{n}",rows)
        if n>1:
            rows=copy.deepcopy(grid);rows[-1]["square_id"]="0";add(f"id-duplicate-{n}",rows)
        add(f"incomplete-{n}",grid[:-1],n)
        for _ in range(12):
            rows=copy.deepcopy(grid)
            for r in rows:
                r["x"]=str(float(r["x"])+rng.uniform(-.2,.2))
                r["y"]=str(float(r["y"])+rng.uniform(-.2,.2))
                r["angle"]=str(rng.uniform(-100,100))
            add(f"random-{n}-{_}",rows)
    # Isolated rotations and large translations, including negative modulo.
    for angle in ["0","-0","1e-60","-1e-60","1e-90","3.141592653589793","-3.141592653589793","100","-100","1.570796326794896619231321691639751442098584699687552910487472296"]:
        for x in ["0","9999","-9999","0.123456789012345678901234567890123456789"]:
            add(f"rotation-{angle}-{x}",[dict(square_id="0",x=x,y=x,angle=angle)])
    # Adversarial Python string/int semantics, not just ordinary decimal CSVs.
    for key in ("square_id","x","y","angle"):
        for value in ("١","０","\u00a00.5\u00a0","9"*90,"\x00",
                      "1e-999999999999999999999999999","-1e9999999999999999999999999"):
            row=dict(square_id="0",x="0",y="0",angle="0");row[key]=value
            add(f"unicode-extreme-{key}-{value}",[row])
    for angle in ("0","1e-30","-1e-30","1.570796326794896619231321691639751442098584699687552910487472296",
                  "3.141592653589793238462643383279502884197169399375105820974944592","100","-100"):
        for exponent in (5,8,9,20,49,50,51,59,60,61,90):
            for sign in (-1,0,1):
                from decimal import Decimal,localcontext
                with localcontext() as ctx:
                    ctx.prec=110;x=str(Decimal(1)+Decimal(sign)*Decimal(10)**-exponent)
                add(f"rotated-contact-{angle}-{exponent}-{sign}",
                    [dict(square_id="0",x="0",y="0",angle=angle),dict(square_id="1",x=x,y="0",angle=angle)])
    return cases

if __name__=="__main__":
    from driver import *
    import multiprocessing,time
    cases=generate();tasks=[(n,r) for _,n,r in cases];start=time.perf_counter()
    with multiprocessing.Pool(3) as p:old=p.map(metric._evaluate_puzzle_worker,tasks)
    pt=time.perf_counter()-start;start=time.perf_counter();new=native(tasks);ct=time.perf_counter()-start
    mismatches=[dict(name=cases[i][0],task=tasks[i],python=a,native=b) for i,(a,b) in enumerate(zip(old,new)) if json.dumps(a)!=json.dumps(b)]
    (ROOT/"fuzz-mismatches.json").write_text(json.dumps(mismatches,indent=2))
    (ROOT/"fuzz-cases.json").write_text(json.dumps(cases))
    print("fuzz",len(cases),"python",pt,"native",ct,"mismatches",len(mismatches));print(json.dumps(mismatches[:12],indent=2))
    raise SystemExit(bool(mismatches))
