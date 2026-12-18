import sys
import io
import contextlib
from collections import Counter, defaultdict

sys.path.insert(0,"..")
with contextlib.redirect_stdout(io.StringIO()):
    import pt_test as portuguese
from deboil import Deboil, normalise


def covered_runs(model,section,minimum=12):
    text,_=normalise(section)
    covered=model._covered(text)
    runs=[]
    start=None
    for index,flag in enumerate(covered+[False]):
        if flag and start is None:
            start=index
        if not flag and start is not None:
            if index-start>=minimum:
                runs.append(text[start:index].strip())
            start=None
    return runs


def grams(text,length=6):
    return {text[index:index+length] for index in range(len(text)-length+1)}


def families(model,sections,similarity=0.5):
    counts=Counter()
    where=defaultdict(set)
    for number,section in enumerate(sections):
        for run in set(covered_runs(model,section)):
            counts[run]+=1
            where[run].add(number)
    groups=[]
    for run,count in sorted(counts.items(),key=lambda item:(-item[1],item[0])):
        run_grams=grams(run)
        for group in groups:
            union=run_grams|group["grams"]
            if len(run_grams&group["grams"])/len(union)>=similarity:
                group["variants"].append(run)
                group["sections"]|=where[run]
                group["grams"]|=run_grams
                break
        else:
            groups.append({"main":run,"variants":[],"sections":set(where[run]),"grams":set(run_grams)})
    return sorted(groups,key=lambda group:-len(group["sections"]))


model=Deboil().fit(portuguese.docs)
for group in families(model,portuguese.docs):
    print(f"{len(group['sections']):>2} sections | {group['main'][:70]}")
    for variant in group["variants"]:
        print(f"             variant: {variant[:70]}")
