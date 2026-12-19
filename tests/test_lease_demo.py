"""The README demo: plain BM25 returns breach paragraphs, soft search the pet clauses."""

import runpy
from pathlib import Path

from deboil import Deboil, SoftBM25
from deboil.io import read_documents, split_documents

ROOT = Path(__file__).resolve().parent.parent
QUERY = "what happens if the tenant keeps a pet without permission"


def test_generator_matches_the_committed_leases(tmp_path):
    make_leases = runpy.run_path(str(ROOT / "scripts" / "make_leases.py"))
    make_leases["main"](str(tmp_path))
    committed = sorted((ROOT / "examples" / "leases").glob("*.md"))
    assert [path.name for path in committed] == sorted(path.name for path in tmp_path.glob("*.md"))
    for path in committed:
        generated = (tmp_path / path.name).read_text(encoding="utf-8")
        assert generated == path.read_text(encoding="utf-8")


def test_soft_search_finds_the_pet_clauses():
    model = Deboil(max_flagged_share=None)
    sections = split_documents(read_documents(ROOT / "examples" / "leases"), "heading", model.rules)
    texts = [section.text for section in sections]
    model.fit(texts)
    soft = SoftBM25(model).index(texts).search(QUERY, k=3)
    plain = SoftBM25(model, weight=1.0).index(texts).search(QUERY, k=3)
    assert all(". Pets" in texts[hit.position] for hit in soft)
    assert not any(". Pets" in texts[hit.position] for hit in plain)
