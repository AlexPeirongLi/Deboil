import sys
sys.path.insert(0,"..")
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import partial_share_test as chinese
    import pt_test as portuguese
from deboil import Deboil,SoftBM25

def evaluate(sections,queries,targets,weight,length):
    model=Deboil(protect=["zh-standards","pt-law"]).fit(sections)
    engine=SoftBM25(model,weight=weight,length=length).index(sections)
    ranks=[]
    for query,target in zip(queries,targets):
        hits=engine.search(query,k=len(sections))
        ranks.append([hit.position for hit in hits].index(target)+1)
    return model.threshold,sum(rank==1 for rank in ranks),sum(ranks)/len(ranks)

for name,sections,queries,targets in [("ZH",chinese.sections,chinese.queries,list(range(8))),("PT",portuguese.docs,portuguese.queries,[32+index for index in range(8)])]:
    for label,weight,length in [("plain",1.0,"plain"),("soft",0.2,"content")]:
        threshold,top,mean=evaluate(sections,queries,targets,weight,length)
        print(f"{name} {label}: threshold {threshold} sections, top-1 {top}/8, mean rank {mean:.2f}")

model=Deboil(protect=["zh-standards"]).fit(chinese.sections)
probe="违反本办法规定的，由县级以上人民政府有关主管部门责令限期改正，按GB 50010-2010第6.2.3条执行。"
mask=model.transform([probe])[0]
print("protected:",[probe[start:end] for start,end in mask.protected_spans])
print("hard text:",mask.hard_text())
model.save("/tmp/model.json")
again=Deboil.load("/tmp/model.json")
print("save/load identical masks:",model.transform(chinese.sections)==again.transform(chinese.sections))
other=Deboil(protect=["zh-standards"]).fit(chinese.sections)
other.save("/tmp/model2.json")
print("deterministic model file:",open("/tmp/model.json","rb").read()==open("/tmp/model2.json","rb").read())
