# deboil

Leis, contratos, normas e regulamentos repetem as mesmas frases em centenas de
secções: regimes contraordenacionais, cláusulas de lei aplicável, "salvo
disposição em contrário". A pesquisa por palavras-chave e o agrupamento tratam
essas frases partilhadas como sinal, por isso secções sem relação parecem
semelhantes e as cláusulas longas recebem pontuações BM25 demasiado baixas.

O deboil encontra a redação que se repete numa coleção e:

- **reduz o seu peso na pesquisa** (modo soft): as palavras repetidas contam 0,2
  e o comprimento da secção conta apenas as palavras que não se repetem;
- **remove-a para agrupamento e embeddings** (modo hard), para que as secções se
  agrupem por tema e não por modelo de texto.

O LLM recebe sempre o texto original. O deboil só altera a pontuação e o
agrupamento.

```python
from deboil import Deboil, SoftBM25

model = Deboil().fit(sections)
hits = SoftBM25(model).index(sections).search("qual a coima se o empreiteiro não verificar os andaimes", k=8)
```

```bash
pip install deboil
deboil scan secoes.jsonl --format html --out relatorio.html
deboil search secoes.jsonl "a sua pergunta" --compare
```

O pacote de regras `pt-law` protege referências como "Decreto-Lei n.º 273/2003"
e "artigo 12.º"; os montantes em euros só são ocultados por inteiro.

Documentação: <https://alexpeirongli.github.io/deboil/> · Licença: Apache 2.0
