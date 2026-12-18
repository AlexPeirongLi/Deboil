import itertools
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sections = [
    "违反本办法规定的，由县级以上人民政府有关主管部门责令改正，处一万元以上五万元以下的罚款。施工单位未按规定设置安全防护设施。",
    "违反本办法规定的，由县级以上人民政府有关主管部门责令改正，处一万元以上五万元以下的罚款。监理单位未对混凝土强度进行抽检。",
    "违反本办法规定的，由县级以上人民政府有关主管部门责令改正，处一万元以上五万元以下的罚款。建设单位擅自变更坝体设计图纸。",
    "违反本办法规定的，由县级以上人民政府有关主管部门责令改正，处一万元以上五万元以下的罚款。检测机构出具虚假的钢筋检测报告。",
    "大坝泄洪闸门应每年进行一次全面检查，检查结果应报水行政主管部门备案。",
    "混凝土养护时间不应少于十四天，冬季施工应采取保温措施。",
]

def char_ngrams(text, n):
    return {text[i:i + n] for i in range(len(text) - n + 1)}

def find_boilerplate(texts, n=6, min_share=0.5):
    counts = Counter()
    for text in texts:
        counts.update(char_ngrams(text, n))
    limit = min_share * len(texts)
    return {gram for gram, count in counts.items() if count >= limit}

def mask(text, boilerplate, n=6):
    keep = [True] * len(text)
    for i in range(len(text) - n + 1):
        if text[i:i + n] in boilerplate:
            for j in range(i, i + n):
                keep[j] = False
    return "".join(character for character, flag in zip(text, keep) if flag)

def mean_pair_similarity(texts, indexes):
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(texts)
    scores = [cosine_similarity(matrix[a], matrix[b])[0, 0] for a, b in itertools.combinations(indexes, 2)]
    return sum(scores) / len(scores)

boilerplate = find_boilerplate(sections)
cleaned = [mask(text, boilerplate) for text in sections]

penalty_clauses = [0, 1, 2, 3]
print("Cleaned penalty clauses:")
for index in penalty_clauses:
    print("  ", cleaned[index])
print("Mean similarity between the 4 unrelated penalty clauses")
print("  before filter:", round(mean_pair_similarity(sections, penalty_clauses), 3))
print("  after filter: ", round(mean_pair_similarity(cleaned, penalty_clauses), 3))
print("Clauses without boilerplate unchanged:", cleaned[4] == sections[4] and cleaned[5] == sections[5])
