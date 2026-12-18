import time,random,math
from collections import Counter
import pt_test as P, partial_share_test as C

def df_counts(texts,n=6):
    c=Counter()
    for t in texts:
        c.update({hash(t[i:i+n]) for i in range(len(t)-n+1)})
    return c

def auto_share(texts,n=6,floor=3):
    c=df_counts(texts,n); N=len(texts)
    vals=sorted({v for v in c.values() if v>=floor})
    hist=Counter(v for v in c.values() if v>=floor)
    best=None;bestgap=0
    for a,b in zip(vals,vals[1:]):
        gap=math.log(b)-math.log(a)
        if gap>bestgap: bestgap,best=gap,b
    return (best or floor)/N, hist

for name,texts in [("PT",P.nd),("ZH",C.sections)]:
    s,h=auto_share(texts)
    print(name,"N",len(texts),"auto min_share",round(s,3),"DF histogram (df:count)",dict(sorted(h.items())))

random.seed(0)
words=[ "".join(random.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(random.randint(3,9))) for _ in range(5000)]
boiler=[" ".join(random.choices(words,k=25)) for _ in range(20)]
secs=[]
for i in range(10000):
    body=" ".join(random.choices(words,k=50))
    if random.random()<0.4: body+= " "+random.choice(boiler)
    secs.append(body)
chars=sum(map(len,secs))
t=time.time(); c=df_counts(secs); t1=time.time()-t
thr=0.02*len(secs); bset={k for k,v in c.items() if v>=thr}
t=time.time()
masked=0
for s in secs:
    cov=bytearray(len(s))
    for i in range(len(s)-5):
        if hash(s[i:i+6]) in bset:
            cov[i:i+6]=b"\x01"*6
    masked+=sum(cov)
t2=time.time()-t
print(f"10k sections, {chars/1e6:.1f}M chars: count {t1:.1f}s, mask {t2:.1f}s, distinct 6-grams {len(c)/1e6:.1f}M, boilerplate grams {len(bset)}, masked share {masked/chars:.0%}")
