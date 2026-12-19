import pytest

from deboil import Deboil, DeboilError, DeboilWarning
from deboil.differences import template_differences

BREACH = (
    "If the tenant breaks any term of this agreement the landlord may serve written notice "
    "and recover all reasonable costs of putting the matter right from the deposit."
)
NOTICE = "Either party may end this tenancy by giving two months written notice to the other."


def leases(missing_breach="lease-5"):
    sections, documents = [], []
    for number, (tenant, rent) in enumerate(
        [
            ("Mei Lin", "£1,125"),
            ("Omar Haddad", "£1,025"),
            ("Luis Ortega", "£2,100"),
            ("Ana Silva", "£980"),
            ("Tom Reid", "£1,400"),
            ("Jo Park", "£1,250"),
        ],
        1,
    ):
        name = f"lease-{number}"
        sections.append(f"The tenant {tenant} pays {rent} each month.")
        documents.append(name)
        if name != missing_breach:
            sections.append(BREACH)
            documents.append(name)
        sections.append(NOTICE)
        documents.append(name)
    return sections, documents


def test_added_passages_are_the_filled_in_parts():
    sections, documents = leases()
    model = Deboil.for_templates().fit(sections)
    results = template_differences(model, sections, documents)
    assert [result.document for result in results] == [f"lease-{n}" for n in range(1, 7)]
    first = results[0]
    texts = " | ".join(passage.text for passage in first.added)
    assert "Mei Lin" in texts
    assert "1,125" in texts
    assert "landlord" not in texts
    passage = first.added[0]
    assert sections[passage.section][passage.start : passage.end] == passage.text
    assert 0.5 < first.template_share < 1


def test_missing_template_phrase_is_reported():
    sections, documents = leases()
    model = Deboil.for_templates().fit(sections)
    found = template_differences(model, sections, documents)
    results = {result.document: result for result in found}
    missing = results["lease-5"].missing
    assert any("landlord may serve written notice" in phrase for phrase in missing)
    assert results["lease-1"].missing == ()


def test_without_a_template_everything_is_added():
    unrelated = [
        "The garden is shared with the flat upstairs.",
        "Bins go out on Tuesday night.",
        "The boiler was serviced in March.",
        "Keys are kept by the agent.",
        "The loft is not part of the let.",
    ]
    with pytest.warns(DeboilWarning, match="unreliable"):
        model = Deboil().fit(unrelated)
    results = template_differences(model, unrelated, ["a"] * 5)
    assert results[0].template_share == 0
    assert [passage.text for passage in results[0].added] == [text[:-1] for text in unrelated]


def test_sections_are_their_own_documents_by_default():
    sections, _ = leases()
    model = Deboil.for_templates().fit(sections)
    results = template_differences(model, sections)
    assert len(results) == len(sections)


def test_bad_arguments(chinese_model):
    model = chinese_model
    with pytest.raises(DeboilError, match="1 document names"):
        template_differences(model, ["a", "b"], ["x"])
    with pytest.raises(DeboilError, match="common_share"):
        template_differences(model, ["a"], common_share=0)
    with pytest.raises(DeboilError, match="1 masks"):
        template_differences(model, ["a", "b"], masks=model.transform(["a"]))
