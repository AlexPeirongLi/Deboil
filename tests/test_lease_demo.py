"""The README demo: plain BM25 returns breach paragraphs, soft search the pet clauses."""

import re
import runpy
from pathlib import Path

import pytest

from deboil import Deboil, DeboilWarning, SoftBM25
from deboil.io import read_documents, split_documents

ROOT = Path(__file__).resolve().parent.parent
QUERY = "what happens if the tenant keeps a pet without permission"
ADDRESS = re.compile(r"(\d+ [A-Z][a-z]+ (?:Street|Road|Lane|Avenue|Close|Hill|Row|Way|Court))")


def test_generator_matches_the_committed_leases(tmp_path):
    make_leases = runpy.run_path(str(ROOT / "scripts" / "make_leases.py"))
    make_leases["main"](str(tmp_path))
    committed = sorted((ROOT / "examples" / "leases").glob("*.md"))
    assert [path.name for path in committed] == sorted(path.name for path in tmp_path.glob("*.md"))
    for path in committed:
        generated = (tmp_path / path.name).read_text(encoding="utf-8")
        assert generated == path.read_text(encoding="utf-8")


def test_soft_search_finds_the_pet_clauses():
    model = Deboil()
    sections = split_documents(read_documents(ROOT / "examples" / "leases"), "heading", model.rules)
    texts = [section.text for section in sections]
    model.fit(texts)
    soft = SoftBM25(model).index(texts).search(QUERY, k=3)
    plain = SoftBM25(model, weight=1.0).index(texts).search(QUERY, k=3)
    assert all(". Pets" in texts[hit.position] for hit in soft)
    assert not any(". Pets" in texts[hit.position] for hit in plain)


def address_questions(texts):
    questions = []
    for position, text in enumerate(texts):
        address = ADDRESS.search(text)
        if address:
            questions.append((f"what is the deposit for the flat at {address.group(1)}", position))
    return questions


def test_template_preset_picks_the_right_lease():
    texts = [document.text for document in read_documents(ROOT / "examples" / "leases")]
    questions = address_questions(texts)
    assert len(questions) == 20

    def right_first(model, weight):
        engine = SoftBM25(model, weight=weight).index(texts)
        return sum(
            engine.search(question, 1)[0].position == target for question, target in questions
        )

    with pytest.warns(DeboilWarning, match="no repeated template found"):
        default = Deboil().fit(texts)
    assert default.boilerplate == ()
    templates = Deboil.for_templates().fit(texts)
    assert templates.threshold == 3
    assert right_first(templates, 1.0) == 17
    assert right_first(templates, 0.2) == 18


def test_template_preset_matches_the_default_when_a_peak_is_found():
    model = Deboil()
    sections = split_documents(read_documents(ROOT / "examples" / "leases"), "heading", model.rules)
    texts = [section.text for section in sections]
    assert Deboil.for_templates().fit(texts).boilerplate == model.fit(texts).boilerplate
