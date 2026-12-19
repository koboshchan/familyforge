"""Generate Python-matching Unicode digit/whitespace/repr tables for C++."""
import pathlib,sys,unicodedata
def ranges(values):
    out=[]
    for n in values:
        if out and out[-1][1]+1==n:out[-1][1]=n
        else:out.append([n,n])
    return out
out=["// Generated from Python "+sys.version.split()[0]+", Unicode "+unicodedata.unidata_version+"\n"]
for label,predicate in [("spaces",str.isspace),("nonprint",lambda c:not c.isprintable())]:
    rr=ranges(n for n in range(sys.maxunicode+1) if predicate(chr(n)))
    out.append("static const uint32_t "+label+"[][2]={"+",".join("{%d,%d}"%tuple(r) for r in rr)+"};\n")
digits=[n for n in range(sys.maxunicode+1) if unicodedata.category(chr(n))=="Nd"]
starts=[n for n in digits if unicodedata.decimal(chr(n))==0]
out.append("static const uint32_t digit_starts[]={"+",".join(map(str,starts))+"};\n")
pathlib.Path(__file__).with_name("unicode_tables.h").write_text("".join(out))
