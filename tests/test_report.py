from deboil import Deboil
from tests.data import toy_chinese, toy_portuguese


def test_scan_summarises_the_collection(chinese_model):
    report = chinese_model.scan(toy_chinese.sections)
    assert report.section_count == 40
    assert report.threshold == 8
    assert report.affected_sections == 8
    assert 0 < report.mean_share < 0.2
    assert len(report.families) == 1
    assert report.sections[0].boilerplate_share > 0.7
    assert report.sections[-1].boilerplate_share == 0
    assert any("not reliable below 200" in warning for warning in report.warnings)


def test_scan_uses_given_ids(portuguese_model):
    ids = [f"doc-{number}" for number in range(len(toy_portuguese.sections))]
    report = portuguese_model.scan(toy_portuguese.sections, ids)
    assert {section.id for section in report.sections} == set(ids)


def test_redacted_report_has_no_section_text(chinese_model):
    data = chinese_model.scan(toy_chinese.sections).to_dict(redact=True)
    assert all("hard_text" not in section for section in data["sections"])
    assert data["families"][0]["main"]


def test_warnings_for_nothing_found_and_full_boilerplate():
    unrelated = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]
    report = Deboil(min_share=1.0).fit(unrelated).scan(unrelated)
    assert "no boilerplate found" in report.warnings
    repeated = ["the very same sentence"] * 6
    report = Deboil(min_share=0.5).fit(repeated).scan(repeated)
    assert "6 sections are entirely boilerplate" in report.warnings
