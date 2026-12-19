# deboil

法规、合同、标准和制度文件中，同样的句子会在成百上千个条文里重复出现：罚则、
适用法律条款、"除另有约定外"等。关键词检索和聚类会把这些共享措辞当作有效信号，
于是无关的条文看起来很相似，而包含大段套话的长条文在 BM25 中得分偏低。

deboil 找出在整个文档集合中反复出现的措辞，并且：

- **在检索中降低其权重**（soft 模式）：套话词只计 0.2；
- **聚类时可去除它**（hard 模式，可选），使条文按主题而不是按模板归类。用于检索的向量化仍使用原文。

大模型始终读取原文。deboil 只改变打分和分组。

```python
from deboil import Deboil, SoftBM25

model = Deboil().fit(sections)
hits = SoftBM25(model).index(sections).search("施工单位没有设置安全防护设施要罚款多少", k=8)
```

```bash
pip install deboil
deboil scan sections.jsonl --format html --out report.html
deboil search sections.jsonl "你的问题" --compare
```

中文按字符二元组打分（与 Lucene CJK 分析器相同）。内置规则包 `zh-standards`
保护 GB、JGJ、SL 等标准编号和条款号，`zh-law` 保护《法律名称》、第X条第X款
等引用，金额和日期只会作为整体被隐藏。

文档：<https://alexpeirongli.github.io/deboil/> · 许可证：Apache 2.0
