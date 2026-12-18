from rank_bm25 import BM25Okapi

from boilerplate_demo import find_boilerplate, mask

penalty_sentence = "违反本办法规定的，由县级以上人民政府有关主管部门责令限期改正，逾期不改正的，处一万元以上五万元以下的罚款。"

violations = [
    "施工单位未按规定设置安全防护设施。",
    "监理单位未对混凝土强度进行抽检。",
    "建设单位擅自变更坝体设计图纸。",
    "检测机构出具虚假的钢筋检测报告。",
    "施工单位使用不合格的防水材料。",
    "勘察单位未按规定提交地质勘察报告。",
    "设计单位未执行强制性标准进行设计。",
    "施工单位未对隐蔽工程进行验收。",
]

rules = [
    "施工现场应设置安全防护设施，高处作业人员必须佩戴安全带。",
    "混凝土强度应按批次抽检，养护时间不应少于十四天。",
    "坝体设计图纸经审查批准后，不得擅自变更。",
    "钢筋进场时应进行力学性能检测，检测报告应真实有效。",
    "防水材料进场时应提供出厂合格证和检验报告。",
    "地质勘察报告应查明坝址区的岩土工程条件。",
    "设计文件应符合现行强制性标准的规定。",
    "隐蔽工程在隐蔽前应由监理单位组织验收。",
    "大坝泄洪闸门应每年进行一次全面检查。",
    "冬季施工应采取保温措施，防止混凝土受冻。",
    "施工单位应建立安全生产责任制度。",
    "监理单位应对施工质量实施旁站监理。",
    "建设单位应按合同约定及时支付工程款。",
    "检测机构应具备相应的资质等级。",
    "施工期间应对坝体变形进行监测。",
    "工程竣工后应编制竣工验收报告。",
    "施工用电应符合临时用电安全技术规范。",
    "爆破作业应由具备资格的人员实施。",
    "库区移民安置应符合国家有关规定。",
    "防洪标准应根据工程等级确定。",
    "灌浆材料应满足设计强度要求。",
    "边坡开挖应自上而下分层进行。",
    "工程档案应在竣工后三个月内移交。",
    "施工人员应接受安全教育培训。",
    "排水设施应保持畅通，定期清淤。",
    "观测仪器应在施工期安装并定期校验。",
    "导流隧洞封堵应在汛期前完成。",
    "砂石骨料应进行含泥量检测。",
    "模板拆除应在混凝土达到规定强度后进行。",
    "工程质量事故应及时报告主管部门。",
    "围堰拆除应编制专项施工方案。",
    "施工单位应制定应急救援预案。",
]

sections = [penalty_sentence + violation for violation in violations] + rules

queries = [
    "施工单位没有设置安全防护设施要罚款多少",
    "监理单位不抽检混凝土强度会被怎么处罚",
    "建设单位擅自改坝体设计图纸怎么处罚",
    "检测机构出具虚假钢筋检测报告罚款",
    "施工单位用了不合格防水材料怎么处罚",
    "勘察单位不提交地质勘察报告的罚款",
    "设计单位不执行强制性标准怎么处罚",
    "隐蔽工程没有验收施工单位怎么处罚",
]

def bigrams(text):
    return [text[i:i + 2] for i in range(len(text) - 1)]

def ranks(documents):
    model = BM25Okapi([bigrams(document) for document in documents])
    result = []
    for query_index, query in enumerate(queries):
        scores = model.get_scores(bigrams(query))
        order = sorted(range(len(documents)), key=lambda index: -scores[index])
        result.append(order.index(query_index) + 1)
    return result

boilerplate = find_boilerplate(sections, n=6, min_share=0.1)
cleaned = [mask(section, boilerplate) for section in sections]

share = len(violations) / len(sections)
print("sections:", len(sections), "boilerplate share:", round(share * 100), "%")
print("example cleaned:", cleaned[0])
for name, documents in [("plain BM25", sections), ("BM25 + filter", cleaned)]:
    result = ranks(documents)
    print(name, "ranks of correct clause:", result, "| top-1:", sum(rank == 1 for rank in result), "/", len(result), "| mean rank:", sum(result) / len(result))
changed_rules = sum(1 for original, new in zip(rules, cleaned[len(violations):]) if original != new)
print("rules changed by filter:", changed_rules, "of", len(rules))
