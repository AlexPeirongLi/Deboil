import math,re,sys
from collections import Counter
import pt_test as P
import partial_share_test as C
from boilerplate_demo import find_boilerplate

def coverage(text,boiler,n=6):
    cov=[False]*len(text)
    for i in range(len(text)-n+1):
        if text[i:i+n] in boiler:
            for j in range(i,i+n): cov[j]=True
    return cov

def tokens_pt(text,cov):
    out=[]
    for m in re.finditer(r"\w+",text):
        s,e=m.span(); out.append((m.group(),sum(cov[s:e])/(e-s)>=0.8))
    return out
def tokens_zh(text,cov):
    return [(text[i:i+2],cov[i] and cov[i+1]) for i in range(len(text)-1)]

class SoftBM25:
    def __init__(self,docs,weight,length_mode,k1=1.5,b=0.75):
        self.k1,self.b=k1,b; self.tf=[]; self.len=[]; df=Counter()
        for toks in docs:
            tf=Counter()
            for t,isb in toks: tf[t]+=weight if isb else 1.0
            self.tf.append(tf); df.update(set(t for t,_ in toks))
            L=len(toks) if length_mode=="plain" else max(1,sum(1 for _,isb in toks if not isb))
            self.len.append(L)
        N=len(docs); self.avg=sum(self.len)/N
        self.idf={t:math.log((N-d+0.5)/(d+0.5)+1) for t,d in df.items()}
    def scores(self,q):
        out=[]
        for tf,L in zip(self.tf,self.len):
            s=0
            for t in q:
                f=tf.get(t,0)
                if f: s+=self.idf[t]*f*(self.k1+1)/(f+self.k1*(1-self.b+self.b*L/self.avg))
            out.append(s)
        return out

def evaluate(docs,queries,targets,qtok,weight,length_mode):
    m=SoftBM25(docs,weight,length_mode); top=0; rs=[]
    for q,t in zip(queries,targets):
        sc=m.scores(qtok(q)); r=1+sum(1 for s in sc if s>sc[t]); rs.append(r); top+=r==1
    return f"{top}/{len(queries)} top-1, mean rank {sum(rs)/len(rs):.2f}"

modes=[("plain BM25",1.0,"plain"),("length fix only",1.0,"filtered"),("down-weight 0.5",0.5,"plain"),("down-weight 0.5 + length fix",0.5,"filtered"),("down-weight 0.2 + length fix",0.2,"filtered"),("hard remove (0) + length fix",0.0,"filtered")]

ptb=P.boiler(P.nd)
ptdocs=[tokens_pt(d,coverage(d,ptb)) for d in P.nd]
pttargets=[len(P.rules)+i for i in range(8)]
ptq=lambda q:P.tok(P.norm(q))

zhb=find_boilerplate(C.sections,n=6,min_share=0.1)
zhdocs=[tokens_zh(d,coverage(d,zhb)) for d in C.sections]
zhq=C.bigrams
zh_extra=["哪些违规行为会被处一万元以上五万元以下罚款","逾期不改正的罚款是多少"]
print("Chinese extra boilerplate-targeting queries: any penalty clause counts as correct")
for name,w,lm in modes:
    pt=evaluate(ptdocs,P.queries,pttargets,ptq,w,lm)
    zh=evaluate(zhdocs,C.queries,list(range(8)),zhq,w,lm)
    m=SoftBM25(zhdocs,w,lm); ok=0
    for q in zh_extra:
        sc=m.scores(zhq(q)); best=max(range(len(sc)),key=lambda i:sc[i]); ok+=best<8
    print(f"{name:32s} | PT: {pt:28s} | ZH: {zh:28s} | ZH boilerplate queries top hit is a penalty clause: {ok}/2")
