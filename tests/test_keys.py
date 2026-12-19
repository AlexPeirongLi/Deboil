import pytest

from deboil import Deboil, DeboilError, document_keys, with_keys
from tests.data import toy_chinese

PARTIES = ["Acme Robotics", "Brightwater Farms", "Calder Steel", "Dunmore Bakery", "Ellery Print"]
CLAUSES = [
    "Either party may end this agreement by giving thirty days written notice.",
    "The receiving party shall keep all confidential information secret.",
    "This agreement is governed by the laws of England and Wales.",
]


def contracts():
    sections, documents = [], []
    for party in PARTIES:
        name = party.split()[0] + ".txt"
        sections.append(f"This agreement is made between {party} Limited and the supplier.")
        sections.extend(CLAUSES)
        sections.append(f"Notices go to {party}, attention of the managing director.")
        documents.extend([name] * (len(CLAUSES) + 2))
    return sections, documents


def test_keys_are_the_words_only_one_document_uses():
    sections, documents = contracts()
    model = Deboil(min_prominence=None).fit(sections)
    keys = document_keys(model, sections, documents)
    assert list(keys) == ["Acme.txt", "Brightwater.txt", "Calder.txt", "Dunmore.txt", "Ellery.txt"]
    assert keys["Calder.txt"] == ["Calder Steel"]
    for phrases in keys.values():
        assert not any("agreement" in phrase.lower() for phrase in phrases)


def test_keys_keep_the_most_common_spelling_and_respect_count():
    sections = [
        "Payment to DOITX within ten days.",
        "Doitx pays the fees. Contact Doitx at the office.",
        "Payment to Brava within ten days.",
        "Brava pays the fees. Contact Brava at the office.",
        "Payment to Corvo within ten days.",
        "Corvo pays the fees. Contact Corvo at the office.",
    ]
    documents = ["a", "a", "b", "b", "c", "c"]
    keys = document_keys(
        Deboil.for_templates().fit(sections), sections, documents, count=1, max_document_share=0.4
    )
    assert keys["a"] == ["Doitx"]
    assert keys["b"] == ["Brava"]
    assert all(len(phrases) <= 1 for phrases in keys.values())


def test_numbers_alone_are_not_keys():
    names = ["Acme", "Brava", "Corvo", "Dalby", "Elsted"]
    sections = [f"Fee {1200 + 100 * number} for {name}." for number, name in enumerate(names)]
    keys = document_keys(Deboil.for_templates().fit(sections), sections, names)
    assert keys == {name: [name] for name in names}


def test_chinese_keys_join_overlapping_bigrams(chinese_model):
    sections = toy_chinese.sections
    documents = [f"d{number // 4}" for number in range(len(sections))]
    keys = document_keys(chinese_model, sections, documents, count=3)
    assert len(keys) == 10
    for phrases in keys.values():
        for phrase in phrases:
            assert phrase in "".join(sections)


def test_with_keys_writes_a_header():
    keyed = with_keys(["text one", "text two"], ["a.txt", "b.txt"], {"a.txt": ["Acme", "Haifa"]})
    assert keyed == ["a.txt; Acme; Haifa\n\ntext one", "b.txt\n\ntext two"]
    no_names = with_keys(["text one", "text two"], ["a", "b"], {"a": ["Acme"]}, names=False)
    assert no_names == ["Acme\n\ntext one", "text two"]


def test_bad_arguments(chinese_model):
    with pytest.raises(DeboilError, match="1 document names for 2 sections"):
        document_keys(Deboil(), ["a b", "c d"], ["x"])
    with pytest.raises(DeboilError, match="count"):
        document_keys(Deboil(), ["a"], ["x"], count=0)
    with pytest.raises(DeboilError, match="max_document_share"):
        document_keys(Deboil(), ["a"], ["x"], max_document_share=0)
    masks = chinese_model.transform(["a b"])
    with pytest.raises(DeboilError, match="1 masks for 2 sections"):
        document_keys(chinese_model, ["a b", "c d"], ["x", "y"], masks=masks)
    with pytest.raises(DeboilError, match="1 document names"):
        with_keys(["a", "b"], ["x"], {})
