import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from deboil import Deboil, SoftBM25

app=typer.Typer()


def read_sections(path):
    location=Path(path)
    if location.is_dir():
        files=sorted(location.rglob("*.txt"))
        return [file.stem for file in files],[file.read_text(encoding="utf-8-sig") for file in files]
    identifiers=[]
    texts=[]
    for line_number,line in enumerate(location.read_text(encoding="utf-8-sig").splitlines()):
        if line.strip():
            row=json.loads(line)
            identifiers.append(str(row.get("id",line_number)))
            texts.append(row["text"])
    return identifiers,texts


@app.command()
def search(path: str, query: str, k: int=3, compare: bool=False, preview: str="content"):
    identifiers,texts=read_sections(path)
    model=Deboil(protect=["zh-standards"]).fit(texts)
    masks=model.transform(texts)
    soft=SoftBM25(model).index(texts)
    console=Console()
    def show(hit):
        text=masks[hit.position].hard_text() if preview=="content" else texts[hit.position]
        return f"[bold]{identifiers[hit.position]}[/bold] {hit.score:.2f}\n{text[:28]}"
    table=Table(title=f"query: {query}",show_lines=True)
    if compare:
        plain=SoftBM25(model,weight=1.0,length="plain").index(texts)
        table.add_column("plain BM25")
    table.add_column("deboil (soft)")
    soft_hits=soft.search(query,k)
    plain_hits=plain.search(query,k) if compare else None
    for rank in range(k):
        row=[show(plain_hits[rank])] if compare else []
        row.append(show(soft_hits[rank]))
        table.add_row(*row)
    console.print(table)


if __name__=="__main__":
    app()
