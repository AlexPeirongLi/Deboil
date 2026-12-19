import json

import pytest

from deboil import DeboilError
from deboil.io import Section, read_documents, split_documents
from deboil.protect import RuleSet, load_rulepacks


def test_reads_folder_of_text_files_in_order(tmp_path):
    (tmp_path / "b.md").write_text("second", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.txt").write_bytes("\ufefffirst".encode())
    (tmp_path / "skip.pdf").write_text("ignored", encoding="utf-8")
    assert read_documents(tmp_path) == [Section("b.md", "second"), Section("sub/a.txt", "first")]


def test_empty_folder(tmp_path):
    with pytest.raises(DeboilError, match=r"no \.txt or \.md"):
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
