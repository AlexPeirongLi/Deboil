from deboil import Deboil
from deboil.mask import Mask
from deboil.report import render_html
from deboil.report.html import SIDE_BY_SIDE_SAMPLE, highlight
from tests.data import toy_chinese, toy_portuguese


def test_page_is_self_contained(chinese_model):
    masks = chinese_model.transform(toy_chinese.sections)
    page = render_html(chinese_model.scan(toy_chinese.sections), masks, title="dams <test>")
    assert page.startswith("<!DOCTYPE html>")
    assert "<title>dams &lt;test&gt;</title>" in page
    assert "http" not in page
    assert "<script" not in page
    assert "Phrase families" in page
    assert 'class="boilerplate"' in page


def test_redacted_page_has_no_section_text(chinese_model):
    masks = chinese_model.transform(toy_chinese.sections)
    page = render_html(chinese_model.scan(toy_chinese.sections), masks, redact=True)
    assert "施工单位未按规定设置安全防护设施" not in page
    assert "<h2>Sections</h2>" not in page


def test_highlight_marks_protected_atomic_and_boilerplate():
    model = Deboil(max_flagged_share=None, protect=["generic", "pt-law"]).fit(
        toy_portuguese.sections
    )
    text = "Paga 150 euros, nos termos do artigo 12.º, aplica-se."
    html = highlight(model.transform([text])[0])
    assert '<span class="protected">artigo 12.º</span>' in html
    assert 'class="atomic">150 euros</span>' in html


def test_highlight_escapes_and_keeps_line_breaks():
    mask = Mask(
        "a<b\nc", ("a", "b", "c"), (False, False, False), ((0, 1), (2, 3), (4, 5)), (), (), 0
    )
    assert highlight(mask) == "a&lt;b<br>c"


def test_large_collections_show_a_sample():
    sections = [f"shared closing clause for item {number} of the list" for number in range(2100)]
    model = Deboil(max_flagged_share=None).fit(sections)
    masks = model.transform(sections)
    page = render_html(model.scan(sections), masks)
    assert f"Showing a sample of {SIDE_BY_SIDE_SAMPLE} of 2,100 sections" in page
    assert page.count('<div class="section">') == SIDE_BY_SIDE_SAMPLE
