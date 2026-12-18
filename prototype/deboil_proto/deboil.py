import json
import math
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy
import regex
import yaml

SCHEMA_VERSION=1
CJK_CHARACTER=regex.compile(r"\p{Han}")
TOKEN_PATTERN=regex.compile(r"\p{Han}|[^\W\p{Han}]+")
RULEPACK_FOLDER=Path(__file__).resolve().parent.parent/"rulepacks"


class DeboilError(Exception):
    pass


class NotFittedError(DeboilError):
    pass


class TooFewSectionsError(DeboilError):
    pass


class ModelVersionError(DeboilError):
    pass


@dataclass
class Config:
    ngram_length: int=6
    min_share: object="auto"
    min_sections: int=20
    cover_threshold: float=0.8
    protect: list=field(default_factory=list)
    allow: list=field(default_factory=list)


@dataclass(frozen=True)
class Mask:
    original: str
    tokens: tuple
    flags: tuple
    spans: tuple
    protected_spans: tuple
    boilerplate_share: float

    def hard_text(self):
        pieces=[]
        position=0
        for (start,end),flag in zip(self.spans,self.flags):
            if flag:
                pieces.append(self.original[position:start])
                position=end
        pieces.append(self.original[position:])
        joined=regex.sub(r"\s+"," ","".join(pieces))
        return regex.sub(r"^[\p{P}\s]+|(?<=[\p{P}])[\p{P}\s]+","",joined).strip()


def normalise(text,lowercase=True):
    normalised=[]
    offsets=[]
    for index,character in enumerate(text):
        piece=unicodedata.normalize("NFKC",character)
        if lowercase:
            piece=piece.lower()
        for part in piece:
            normalised.append(part)
            offsets.append(index)
    return "".join(normalised),offsets


def load_rulepacks(names):
    protect=[]
    atomic=[]
    for name in names:
        path=Path(name) if name.endswith(".yaml") else RULEPACK_FOLDER/f"{name}.yaml"
        pack=yaml.safe_load(path.read_text(encoding="utf-8"))
        for kind,target in (("protect",protect),("atomic",atomic)):
            for rule in pack.get(kind,[]):
                pattern=regex.compile(rule["pattern"])
                for example in rule.get("examples",[]):
                    if not pattern.fullmatch(example):
                        raise DeboilError(f"{pack['name']}/{rule['name']}: example {example!r} does not match")
                target.append(pattern)
    return protect,atomic


def scoring_terms(text,flags_by_character):
    terms=[]
    for match in TOKEN_PATTERN.finditer(text):
        start,end=match.span()
        terms.append((match.group(),start,end))
    result=[]
    for index,(token,start,end) in enumerate(terms):
        if CJK_CHARACTER.fullmatch(token):
            if index+1<len(terms) and CJK_CHARACTER.fullmatch(terms[index+1][0]) and terms[index+1][1]==end:
                next_end=terms[index+1][2]
                result.append((token+terms[index+1][0],start,next_end,all(flags_by_character[start:next_end])))
        else:
            result.append((token,start,end,flags_by_character[start:end].count(True)/(end-start)>=0.8))
    return result


class Deboil:
    def __init__(self,config=None,**overrides):
        self.config=config or Config()
        for key,value in overrides.items():
            setattr(self.config,key,value)
        self.boilerplate=None
        self.threshold=None
        self.protect_patterns,self.atomic_patterns=load_rulepacks(self.config.protect)

    def _ngrams(self,text):
        length=self.config.ngram_length
        return [text[index:index+length] for index in range(len(text)-length+1)]

    def fit(self,sections):
        texts=[normalise(section)[0] for section in sections]
        if len(texts)<5:
            raise TooFewSectionsError(f"{len(texts)} sections; at least 5 needed")
        frequency=Counter()
        for text in texts:
            frequency.update(set(self._ngrams(text)))
        if self.config.min_share=="auto":
            floor=max(3,len(texts)//100)
            histogram=Counter(value for value in frequency.values() if value>=floor)
            count=max(sorted(histogram),key=lambda value:histogram[value]) if histogram else len(texts)
        else:
            count=math.ceil(self.config.min_share*len(texts))
        self.threshold=count
        self.boilerplate=sorted(gram for gram,value in frequency.items() if value>=count)
        self._boilerplate_set=set(self.boilerplate)
        return self

    def _covered(self,text):
        length=self.config.ngram_length
        covered=[False]*len(text)
        for index,gram in enumerate(self._ngrams(text)):
            if gram in self._boilerplate_set:
                covered[index:index+length]=[True]*length
        return covered

    def transform(self,sections):
        if self.boilerplate is None:
            raise NotFittedError("call fit() first")
        masks=[]
        for section in sections:
            text,offsets=normalise(section)
            cased,cased_offsets=normalise(section,lowercase=False)
            if cased_offsets!=offsets:
                cased=text
            covered=self._covered(text)
            protected=[]
            for pattern in self.protect_patterns:
                for match in pattern.finditer(cased):
                    covered[match.start():match.end()]=[False]*(match.end()-match.start())
                    protected.append((offsets[match.start()],offsets[match.end()-1]+1))
            for pattern in self.atomic_patterns:
                for match in pattern.finditer(cased):
                    if not all(covered[match.start():match.end()]):
                        covered[match.start():match.end()]=[False]*(match.end()-match.start())
            for phrase in self.config.allow:
                for match in regex.finditer(regex.escape(normalise(phrase)[0]),text):
                    covered[match.start():match.end()]=[False]*(match.end()-match.start())
            terms=scoring_terms(text,covered)
            tokens=tuple(term for term,_,_,_ in terms)
            flags=tuple(flag for _,_,_,flag in terms)
            spans=tuple((offsets[start],offsets[end-1]+1) for _,start,end,_ in terms)
            share=sum(flags)/len(flags) if flags else 0.0
            masks.append(Mask(section,tokens,flags,spans,tuple(sorted(set(protected))),share))
        return masks

    def fit_transform(self,sections):
        return self.fit(sections).transform(sections)

    def save(self,path):
        Path(path).write_text(json.dumps({"schema_version":SCHEMA_VERSION,"config":asdict(self.config),"threshold":self.threshold,"boilerplate":self.boilerplate},ensure_ascii=False,sort_keys=True),encoding="utf-8")

    @classmethod
    def load(cls,path):
        data=json.loads(Path(path).read_text(encoding="utf-8"))
        if data["schema_version"]!=SCHEMA_VERSION:
            raise ModelVersionError(f"model schema {data['schema_version']}, expected {SCHEMA_VERSION}")
        model=cls(Config(**data["config"]))
        model.threshold=data["threshold"]
        model.boilerplate=data["boilerplate"]
        model._boilerplate_set=set(model.boilerplate)
        return model


@dataclass(frozen=True)
class Hit:
    position: int
    score: float


class SoftBM25:
    def __init__(self,model,weight=0.2,k1=1.5,b=0.75,length="content"):
        self.model=model
        self.weight=weight
        self.k1=k1
        self.b=b
        self.length=length

    def index(self,sections):
        masks=self.model.transform(sections)
        self.vocabulary={}
        frequencies=[]
        lengths=[]
        document_frequency=Counter()
        for mask in masks:
            counts=Counter()
            for token,flag in zip(mask.tokens,mask.flags):
                counts[token]+=self.weight if flag else 1.0
            frequencies.append(counts)
            document_frequency.update(set(mask.tokens))
            content=sum(1 for flag in mask.flags if not flag) if self.length=="content" else len(mask.tokens)
            lengths.append(max(1,content))
        total=len(masks)
        average=sum(lengths)/total
        for token in sorted(document_frequency):
            self.vocabulary[token]=len(self.vocabulary)
        self.scores=numpy.zeros((len(self.vocabulary),total),dtype=numpy.float32)
        for column,(counts,length) in enumerate(zip(frequencies,lengths)):
            for token,value in counts.items():
                frequency=document_frequency[token]
                inverse=math.log(1+(total-frequency+0.5)/(frequency+0.5))
                self.scores[self.vocabulary[token],column]=inverse*value/(value+self.k1*(1-self.b+self.b*length/average))
        return self

    def search(self,query,k=10):
        text,_=normalise(query)
        terms=[term for term,_,_,_ in scoring_terms(text,[False]*len(text))]
        rows=[self.vocabulary[term] for term in terms if term in self.vocabulary]
        totals=self.scores[rows].sum(axis=0) if rows else numpy.zeros(self.scores.shape[1])
        order=sorted(range(len(totals)),key=lambda position:(-totals[position],position))[:k]
        return [Hit(position,float(totals[position])) for position in order]
