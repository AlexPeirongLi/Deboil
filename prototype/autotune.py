from collections import Counter
import pt_test as P, partial_share_test as C
def grams(t,n): return [t[i:i+n] for i in range(len(t)-n+1)]
def tune(texts,n=6,min_run=20,max_frag=0.10,floor=3):
    df=Counter()
    for t in texts: df.update(set(grams(t,n)))
    N=len(texts); out=[]
    for thr in range(floor,N//2+1):
        frag=tot=0
        for t in texts:
            cov=[False]*len(t)
            for i,g in enumerate(grams(t,n)):
                if df[g]>=thr:
                    for j in range(i,i+n): cov[j]=True
            run=0
            for c in cov+[False]:
                if c: run+=1
                else:
                    if run: tot+=run; frag+=run if run<min_run else 0
                    run=0
        out.append((thr,tot,frag/tot if tot else 0))
    for thr,tot,f in out:
        if tot and f<max_frag: return thr/N,out
    return None,out
for name,texts in [("PT",P.nd),("ZH",C.sections)]:
    s,o=tune(texts)
    print(name,"chosen min_share",s,"| first rows (thr, masked chars, fragment ratio):",[(a,b,round(c,2)) for a,b,c in o[:7]])
