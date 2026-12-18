import sys
import io
import contextlib

import regex

sys.path.insert(0,"..")
with contextlib.redirect_stdout(io.StringIO()):
    import pt_test as portuguese
    import partial_share_test as chinese
from deboil import Deboil, normalise, TOKEN_PATTERN
from phrases import families as group_runs
import phrases


def token_phrases(model,section,minimum_tokens=4,cover=0.8,short=3):
    text,_=normalise(section)
    covered=model._covered(text)
    tokens=[]
    for match in TOKEN_PATTERN.finditer(text):
        start,end=match.span()
        tokens.append((start,end,covered[start:end].count(True)/(end-start)>=cover,match.group()))
    phrases_found=[]
    current=[]
    pending=None
    for token in tokens:
        start,end,flag,word=token
        if flag:
            if pending is not None:
                current.append(pending)
                pending=None
            current.append(token)
        elif current and pending is None and len(word)<=short and not regex.fullmatch(r"\p{Han}",word):
            pending=token
        else:
            if len(current)>=minimum_tokens:
                phrases_found.append(text[current[0][0]:current[-1][1]])
            current=[]
            pending=None
    if len(current)>=minimum_tokens:
        phrases_found.append(text[current[0][0]:current[-1][1]])
    return phrases_found


phrases.covered_runs=lambda model,section,minimum=12: token_phrases(model,section)
for name,sections in [("PT",portuguese.docs),("ZH",chinese.sections)]:
    model=Deboil().fit(sections)
    print(f"== {name}")
    for group in group_runs(model,sections):
        print(f"{len(group['sections']):>2} sections | {group['main'][:72]}")
        for variant in group["variants"]:
            print(f"             variant: {variant[:72]}")
