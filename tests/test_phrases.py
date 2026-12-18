from deboil.normalise import normalise
from deboil.phrases import phrase_families, section_phrases
from tests.data import toy_chinese, toy_portuguese


def test_fine_sentence_is_one_family_with_both_variants(portuguese_model):
    families = phrase_families(portuguese_model, toy_portuguese.sections)
    fine = [family for family in families if "contraordenaç" in family.main]
    assert len(fine) == 1
    assert fine[0].sections == tuple(toy_portuguese.targets)
    texts = [fine[0].main, *fine[0].variants]
    assert any(
        text.startswith("pelo empreiteiro. constitui contraordenação grave") for text in texts
    )
    assert any(text.startswith("pelo empreiteiro. constituem contraordenações") for text in texts)
    assert all(text.endswith("a que haja lugar") for text in texts)


def test_templates_are_free_of_topic_words(portuguese_model):
    families = phrase_families(portuguese_model, toy_portuguese.sections)
    mains = [family.main for family in families]
    assert "o empreiteiro deve verificar diariamente as" in mains
    assert "a fiscalização regista no livro de obra qualquer anomalia nas" in mains
    for main in mains:
        for topic in toy_portuguese.topics:
            assert topic not in main


def test_families_are_sorted_by_section_count(portuguese_model):
    families = phrase_families(portuguese_model, toy_portuguese.sections)
    counts = [len(family.sections) for family in families]
    assert counts == sorted(counts, reverse=True)


def test_chinese_penalty_is_one_phrase(chinese_model):
    phrases = section_phrases(chinese_model, toy_chinese.sections)
    assert phrases[0] == [normalise(toy_chinese.penalty_sentence.rstrip("。")).lowered]
    assert all(found == [] for found in phrases[8:])
    families = phrase_families(chinese_model, toy_chinese.sections)
    assert len(families) == 1
    assert families[0].sections == tuple(range(8))
