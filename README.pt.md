# deboil

Coleções feitas a partir de um modelo copiado (contratos de uma minuta-tipo,
arrendamentos, regulamentos, formulários) fazem a pesquisa por palavras-chave e o
agrupamento tratar a redação do modelo como sinal: secções sem relação parecem
semelhantes e o documento certo perde-se entre dezenas de documentos parecidos. O
deboil encontra a redação copiada e reduz o seu peso no BM25, ou remove-a para
agrupamento e embeddings. O LLM recebe sempre o texto original; o deboil só altera
a pontuação e o agrupamento.

O deboil destina-se a coleções muito padronizadas. Primeiro verifica se a coleção
contém de facto um modelo copiado; se não contiver (a maior parte da legislação,
por exemplo, repete frases comuns de forma gradual), não altera nada e a pesquisa
funciona como BM25 simples. Em referências públicas sem modelo partilhado (STARD,
LegalBench-RAG, JurisTCU) não deu ganho consistente, e forçá-lo piorou a pesquisa.

Quando sabe que os documentos partilham um modelo, use `Deboil.for_templates()` ou
`--templates` e indique de que documento vem cada secção. Em 95 acordos de
confidencialidade do ContractNLI, o documento certo ficou em primeiro lugar em
76,2% das perguntas só com o texto (32,0% com BM25 simples), e a cobertura de
caracteres dos 8 primeiros resultados passou de 8,8% para 50,3%.

```python
from deboil import Deboil, SoftBM25

model = Deboil.for_templates().fit(sections)
engine = SoftBM25(model, section_weight=1.0).index(sections, documents=file_names)
hits = engine.search("qual o prazo de aviso prévio no contrato da Acme", k=8)
```

```bash
pip install deboil
deboil scan contratos/ --format html --out relatorio.html
deboil search contratos/ "a sua pergunta" --templates --compare
```

O pacote de regras `pt-law` protege referências como "Decreto-Lei n.º 273/2003"
e "artigo 12.º"; os montantes em euros só são ocultados por inteiro.

Documentação: <https://alexpeirongli.github.io/deboil/> · Licença: Apache 2.0
