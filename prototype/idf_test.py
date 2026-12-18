import math
from collections import Counter
import soft_modes as S
class B2(S.SoftBM25):
    def __init__(self,docs,weight,length_mode,idf_mode):
        super().__init__(docs,weight,length_mode)
        if idf_mode=="content":
            df=Counter(); N=len(docs)
            for toks in docs: df.update(set(t for t,isb in toks if not isb))
            allt=set(t for toks in docs for t,_ in toks)
            self.idf={t:math.log((N-df.get(t,0)+0.5)/(df.get(t,0)+0.5)+1) for t in allt}
def ev(docs,qs,targets,qtok,idf):
    m=B2(docs,0.2,"filtered",idf); top=0; rs=[]
    for q,t in zip(qs,targets):
        sc=m.scores(qtok(q)); r=1+sum(1 for s in sc if s>sc[t]); rs.append(r); top+=r==1
    return f"{top}/8 mean rank {sum(rs)/8:.2f}"
for idf in ["plain","content"]:
    print("IDF",idf,"| PT",ev(S.ptdocs,S.P.queries,S.pttargets,S.ptq,idf),"| ZH",ev(S.zhdocs,S.C.queries,list(range(8)),S.zhq,idf))
