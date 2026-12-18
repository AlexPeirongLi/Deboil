"""Portuguese toy set from the prototype (self-written construction-site rules).

32 rule sections built from four templates, then eight penalty sections that share
a fine sentence in two grammatical variants. Each query asks about one penalty.
"""

topics = [
    "andaimes",
    "escavações",
    "betonagem",
    "cofragens",
    "sinalização do estaleiro",
    "equipamentos de elevação",
    "vedação da obra",
    "drenagem provisória",
]

rules = []
for topic in topics:
    rules.append(
        f"O empreiteiro deve verificar diariamente as {topic} antes do início dos trabalhos."
    )
    rules.append(f"As {topic} devem constar do plano de segurança e saúde da obra.")
    rules.append(f"O dono da obra pode exigir relatórios mensais sobre as {topic}.")
    rules.append(f"A fiscalização regista no livro de obra qualquer anomalia nas {topic}.")

fine_variants = [
    "Constitui contraordenação grave, punível com coima de 2000 a 20000 euros, a violação do "
    "disposto no número anterior, sem prejuízo da responsabilidade civil e criminal a que haja "
    "lugar.",
    "Constituem contraordenações graves, puníveis com coimas de 2000 a 20000 euros, as violações "
    "do disposto nos números anteriores, sem prejuízo da responsabilidade civil e criminal a que "
    "haja lugar.",
]

penalties = [
    f"A falta de verificação das {topic} pelo empreiteiro. " + fine_variants[index % 2]
    for index, topic in enumerate(topics)
]

sections = rules + penalties
queries = [f"qual a coima se o empreiteiro não verificar as {topic}" for topic in topics]
targets = [len(rules) + index for index in range(len(topics))]
