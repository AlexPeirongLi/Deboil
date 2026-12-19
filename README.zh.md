# deboil

由同一模板复制出来的文档集合（同一范本的合同、租约、制度、标准表格）会让关键词
检索和聚类把共享的模板措辞当作有效信号：无关的条款看起来很相似，正确的文档被
大量相似文档淹没。deboil 找出被复制的模板措辞，在 BM25 打分中降低其权重，或在
聚类和向量化时去除它。大模型始终读取原文，deboil 只改变打分和分组。

deboil 面向模板化程度高的文档集合。它会先检查集合中是否真的存在被复制的模板；
如果没有（例如大多数法规，重复措辞分布平滑），就什么也不改，检索结果与普通
BM25 相同。在没有共享模板的公开法律基准（STARD、LegalBench-RAG、JurisTCU）上
它没有稳定收益，强制开启反而更差。

如果你知道文档来自同一模板，请使用 `Deboil.for_templates()` 或 `--templates`，
并告诉索引每个条文来自哪个文档。在 95 份 ContractNLI 保密协议上，正确文档排在
第一位的比例从普通 BM25 的 32.0% 提高到 76.2%（仅用正文），前 8 个结果的字符
召回率从 8.8% 提高到 50.3%。

```python
from deboil import Deboil, SoftBM25

model = Deboil.for_templates().fit(sections)
engine = SoftBM25(model, section_weight=1.0).index(sections, documents=file_names)
hits = engine.search("甲公司的保密义务在协议终止后持续多久", k=8)
```

```bash
pip install deboil
deboil scan contracts/ --format html --out report.html
deboil search contracts/ "你的问题" --templates --compare
```

中文按字符二元组打分（与 Lucene CJK 分析器相同）。内置规则包 `zh-standards`
保护 GB、JGJ、SL 等标准编号和条款号，`zh-law` 保护《法律名称》、第X条第X款
等引用，金额和日期只会作为整体被隐藏。

文档：<https://alexpeirongli.github.io/deboil/> · 许可证：Apache 2.0
