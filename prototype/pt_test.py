import re,unicodedata
from collections import Counter
from rank_bm25 import BM25Okapi
topics=["andaimes","escavações","betonagem","cofragens","sinalização do estaleiro","equipamentos de elevação","vedação da obra","drenagem provisória"]
rules=[]
for t in topics:
    rules.append(f"O empreiteiro deve verificar diariamente as {t} antes do início dos trabalhos.")
    rules.append(f"As {t} devem constar do plano de segurança e saúde da obra.")
    rules.append(f"O dono da obra pode exigir relatórios mensais sobre as {t}.")
    rules.append(f"A fiscalização regista no livro de obra qualquer anomalia nas {t}.")
variants=["Constitui contraordenação grave, punível com coima de 2000 a 20000 euros, a violação do disposto no número anterior, sem prejuízo da responsabilidade civil e criminal a que haja lugar.",
"Constituem contraordenações graves, puníveis com coimas de 2000 a 20000 euros, as violações do disposto nos números anteriores, sem prejuízo da responsabilidade civil e criminal a que haja lugar."]
pen=[]
for i,t in enumerate(topics):
    pen.append(f"A falta de verificação das {t} pelo empreiteiro. "+variants[i%2])
docs=rules+pen
queries=[f"qual a coima se o empreiteiro não verificar as {t}" for t in topics]
def norm(s):
    s=unicodedata.normalize("NFKD",s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))
def grams(s,n): return {s[i:i+n] for i in range(len(s)-n+1)}
def boiler(texts,n=6,share=0.15):
    c=Counter()
    for t in texts: c.update(grams(t,n))
    return {g for g,k in c.items() if k>=share*len(texts)}
def mask(t,b,n=6):
    keep=[True]*len(t)
    for i in range(len(t)-n+1):
        if t[i:i+n] in b:
            for j in range(i,i+n): keep[j]=False
    return "".join(ch if k else " " for ch,k in zip(t,keep))
def tok(s): return re.findall(r"\w+",s)
def run(texts,label):
    bm=BM25Okapi([tok(t) for t in texts]); top=0; ranks=[]
    for qi,q in enumerate(queries):
        sc=bm.get_scores(tok(norm(q))); target=len(rules)+qi
        r=1+sum(1 for s in sc if s>sc[target]); ranks.append(r); top+=r==1
    print(f"{label}: top1 {top}/8, mean rank {sum(ranks)/8:.2f}")
nd=[norm(d) for d in docs]
run(nd,"plain BM25 (words)")
for normalise in [False,True]:
    base=nd if normalise else [d.lower() for d in docs]
    b=boiler(base)
    m=[mask(t,b) for t in base]
    changed=sum(1 for a,c in zip(base[:32],m[:32]) if a!=c)
    left=[m[32+i] for i in range(8)]
    print("accent-fold" if normalise else "no fold", "| rules changed:",changed,"| penalty leftover sample:",re.sub(r"\s+"," ",left[1])[:120])
    run([norm(x) for x in m],"BM25 + filter "+("(fold)" if normalise else "(no fold)"))

print("--- fixes ---")
def mask_words(t,b,n=6):
    cov=[False]*len(t)
    for i in range(len(t)-n+1):
        if t[i:i+n] in b:
            for j in range(i,i+n): cov[j]=True
    out=[]
    for m_ in re.finditer(r"\w+|\W+",t):
        w=m_.group(); s,e=m_.span()
        if re.match(r"\w",w) and sum(cov[s:e])/len(w)>=0.8: out.append(" "*len(w))
        else: out.append(w)
    return "".join(out)
import numpy as np
base=nd; b=boiler(base)
mw=[mask_words(t,b) for t in base]
print("word-level leftover:",re.sub(r"\s+"," ",mw[33]))
run(mw,"BM25 + word-level filter")
def fused(texts_a,texts_b,w=0.5):
    A=BM25Okapi([tok(t) for t in texts_a]); B=BM25Okapi([tok(t) or ["_"] for t in texts_b]); top=0; ranks=[]
    for qi,q in enumerate(queries):
        qa=tok(norm(q)); a=A.get_scores(qa); bb=B.get_scores(qa)
        a=a/(a.max() or 1); bb=bb/(bb.max() or 1); sc=w*a+(1-w)*bb
        t=len(rules)+qi; r=1+sum(1 for s in sc if s>sc[t]); ranks.append(r); top+=r==1
    print(f"fusion w={w}: top1 {top}/8, mean rank {sum(ranks)/8:.2f}")
for w in [0.3,0.5,0.7]: fused(nd,mw,w)

print("--- query-aware ---")
A=BM25Okapi([tok(t) for t in nd]); B=BM25Okapi([tok(t) or ["_"] for t in mw])
bwords=set()
for a,c in zip(nd,mw): bwords|=set(tok(a))-set(tok(c))
top=0; ranks=[]
for qi,q in enumerate(queries):
    sc=np.zeros(len(nd))
    for term in tok(norm(q)):
        sc+= (A if term in bwords else B).get_scores([term])
    t=len(rules)+qi; r=1+sum(1 for s in sc if s>sc[t]); ranks.append(r); top+=r==1
print(f"query-aware: top1 {top}/8, mean rank {sum(ranks)/8:.2f}")
