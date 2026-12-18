import regex
import phrases
import phrases_tokens as T
from deboil import Deboil, normalise, TOKEN_PATTERN


def two_stage(model,sections,gap_cover):
    stage_one=[]
    for section in sections:
        text,_=normalise(section)
        covered=model._covered(text)
        tokens=[(match.start(),match.end(),covered[match.start():match.end()].count(True)/(match.end()-match.start())) for match in TOKEN_PATTERN.finditer(text)]
        runs=[]
        current=None
        for index,(start,end,share) in enumerate(tokens):
            flagged=share>=0.8 or (current is not None and end-start<=3 and index+1<len(tokens) and tokens[index+1][2]>=0.8)
            if flagged:
                current=[index,index] if current is None else [current[0],index]
            elif current is not None:
                runs.append(current)
                current=None
        if current is not None:
            runs.append(current)
        runs=[run for run in runs if run[1]-run[0]+1>=4]
        stage_one.append((text,tokens,runs))
    section_sets={}
    for number,(text,tokens,runs) in enumerate(stage_one):
        for first,last in runs:
            section_sets.setdefault(text[tokens[first][0]:tokens[last][1]],set()).add(number)
    result=[]
    for text,tokens,runs in stage_one:
        joined=[]
        for run in runs:
            if joined:
                previous=joined[-1]
                gap=run[0]-previous[1]-1
                left=text[tokens[previous[0]][0]:tokens[previous[1]][1]]
                right=text[tokens[run[0]][0]:tokens[run[1]][1]]
                gap_share=tokens[previous[1]+1][2] if gap==1 else 0
                same_sections=section_sets.get(left,set())==section_sets.get(right,set())
                if gap==1 and gap_share>=gap_cover and same_sections:
                    previous[1]=run[1]
                    continue
            joined.append(list(run))
        result.append([text[tokens[first][0]:tokens[last][1]] for first,last in joined])
    return result


for gap_cover in (0.5,0.7):
    model=Deboil().fit(T.portuguese.docs)
    computed=two_stage(model,T.portuguese.docs,gap_cover)
    lookup={section:found for section,found in zip(T.portuguese.docs,computed)}
    phrases.covered_runs=lambda model,section,minimum=12: lookup[section]
    print(f"== gap token cover >= {gap_cover}")
    for group in phrases.families(model,T.portuguese.docs):
        print(f"{len(group['sections']):>2} sections | {group['main'][:74]}")
        for variant in group["variants"]:
            print(f"             variant: {variant[:74]}")
