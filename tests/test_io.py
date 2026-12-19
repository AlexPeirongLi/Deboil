import json

import pytest

from deboil import DeboilError
from deboil.io import Section, read_documents, split_documents
from deboil.protect import RuleSet, load_rulepacks


def test_reads_folder_of_text_files_in_order(tmp_path):
    (tmp_path / "b.md").write_text("second", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.txt").write_bytes("\ufefffirst".encode())
    (tmp_path / "skip.rtf").write_text("ignored", encoding="utf-8")
    assert read_documents(tmp_path) == [Section("b.md", "second"), Section("sub/a.txt", "first")]


def test_empty_folder(tmp_path):
    with pytest.raises(DeboilError, match=r"no \.txt, \.md, \.pdf or \.docx"):
        read_documents(tmp_path)


def test_reads_jsonl_with_custom_field(tmp_path):
    path = tmp_path / "data.jsonl"
    rows = [{"id": "x", "body": "one"}, {"body": "two"}]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n\n", encoding="utf-8")
    assert read_documents(path, text_field="body") == [Section("x", "one"), Section("2", "two")]


@pytest.mark.parametrize(
    ("content", "message"), [("{bad", "invalid JSON"), ('{"a": 1}', "no text")]
)
def test_broken_jsonl(tmp_path, content, message):
    path = tmp_path / "data.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(DeboilError, match=message):
        read_documents(path)


def test_reads_csv_with_multiline_cells(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text('id,body\nr1,"line one\nline two"\n,plain\n', encoding="utf-8")
    sections = read_documents(path, column="body")
    assert sections == [Section("r1", "line one\nline two"), Section("2", "plain")]
    with pytest.raises(DeboilError, match="no column 'text'"):
        read_documents(path)


def test_single_file_and_missing_path(tmp_path):
    path = tmp_path / "law.txt"
    path.write_text("whole law", encoding="utf-8")
    assert read_documents(path) == [Section("law.txt", "whole law")]
    with pytest.raises(DeboilError, match="does not exist"):
        read_documents(tmp_path / "missing.txt")


def test_unreadable_file(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_bytes(b"\xff\xfe\xfa")
    with pytest.raises(DeboilError, match="cannot read"):
        read_documents(path)


DOCUMENT = Section("law", "# One\nfirst part\n\n# Two\nsecond part")


def test_split_none_and_paragraph():
    assert split_documents([DOCUMENT], "none", RuleSet()) == [DOCUMENT]
    sections = split_documents([DOCUMENT], "paragraph", RuleSet())
    assert [section.id for section in sections] == ["law#1", "law#2"]


def test_split_heading_and_regex():
    by_heading = split_documents([DOCUMENT], "heading", RuleSet())
    assert [section.text for section in by_heading] == ["# One\nfirst part", "# Two\nsecond part"]
    by_regex = split_documents([DOCUMENT], "regex:^# T", RuleSet())
    assert len(by_regex) == 2


def test_split_article_uses_rule_packs():
    document = Section("lei", "Artigo 1.º\nObjeto.\nArtigo 2.º\nÂmbito.")
    sections = split_documents([document], "article", load_rulepacks(["pt-law"]))
    assert [section.id for section in sections] == ["lei#1", "lei#2"]
    single = split_documents([Section("s", "no headings")], "article", load_rulepacks(["pt-law"]))
    assert single == [Section("s", "no headings", "s")]


@pytest.mark.parametrize(
    ("mode", "message"),
    [("article", "needs a rule pack"), ("regex:(", "invalid split"), ("lines", "unknown split")],
)
def test_bad_split_modes(mode, message):
    with pytest.raises(DeboilError, match=message):
        split_documents([DOCUMENT], mode, RuleSet())


def pdf_bytes(pages):
    """A minimal PDF with one line of Helvetica text per page."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", ""]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        page_number = len(objects) + 1
        kids.append(f"{page_number} 0 R")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 << /Type /Font /Subtype /Type1 "
            f"/BaseFont /Helvetica >> >> >> /Contents {page_number + 1} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream.decode()}\nendstream")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    output = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n{body}\nendobj\n".encode()
    table = len(output)
    output += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    output += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode()
    output += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode()
    output += f"startxref\n{table}\n%%EOF\n".encode()
    return output


def test_reads_pdf_pages_as_paragraphs(tmp_path):
    pytest.importorskip("pypdf")
    (tmp_path / "lease.pdf").write_bytes(pdf_bytes(["The tenant pays rent.", "Pets need consent."]))
    (sections,) = read_documents(tmp_path)
    assert sections.id == "lease.pdf"
    assert sections.text == "The tenant pays rent.\n\nPets need consent."
    pieces = split_documents([sections], "paragraph", RuleSet())
    assert [piece.text for piece in pieces] == ["The tenant pays rent.", "Pets need consent."]


def test_pdf_without_text_or_broken(tmp_path):
    pytest.importorskip("pypdf")
    empty = tmp_path / "scan.pdf"
    empty.write_bytes(pdf_bytes([""]))
    with pytest.raises(DeboilError, match="OCR"):
        read_documents(empty)
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf")
    with pytest.raises(DeboilError, match="cannot read"):
        read_documents(broken)


def test_reads_docx_headings_as_markdown(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_heading("Rental agreement", level=0)
    document.add_heading("1. Rent", level=1)
    document.add_paragraph("The tenant pays rent monthly.")
    document.add_paragraph("")
    document.add_heading("2. Pets", level=2)
    document.add_paragraph("Pets need consent.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Rent"
    table.rows[0].cells[1].text = "£900"
    document.save(str(tmp_path / "lease.docx"))
    (tmp_path / "~$lease.docx").write_bytes(b"lock")
    (section,) = read_documents(tmp_path)
    assert section.text == (
        "# Rental agreement\n\n# 1. Rent\nThe tenant pays rent monthly.\n\n"
        "## 2. Pets\nPets need consent.\nRent | £900"
    )
    pieces = split_documents([section], "heading", RuleSet())
    assert [piece.text.splitlines()[0] for piece in pieces] == [
        "# Rental agreement",
        "# 1. Rent",
        "## 2. Pets",
    ]


def test_broken_docx(tmp_path):
    pytest.importorskip("docx")
    path = tmp_path / "broken.docx"
    path.write_bytes(b"not a zip")
    with pytest.raises(DeboilError, match="cannot read"):
        read_documents(path)


def test_missing_extra_is_explained(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def without_office(name, *arguments, **keywords):
        if name in ("pypdf", "docx"):
            raise ImportError(name)
        return real_import(name, *arguments, **keywords)

    monkeypatch.setattr(builtins, "__import__", without_office)
    (tmp_path / "a.pdf").write_bytes(b"x")
    (tmp_path / "b.docx").write_bytes(b"x")
    with pytest.raises(DeboilError, match=r"deboil\[pdf\]"):
        read_documents(tmp_path / "a.pdf")
    with pytest.raises(DeboilError, match=r"deboil\[docx\]"):
        read_documents(tmp_path / "b.docx")
