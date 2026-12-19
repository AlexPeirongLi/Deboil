import json
import random
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from deboil import Deboil
from deboil.cli import app

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
runner = CliRunner()


@pytest.fixture
def portuguese(tmp_path):
    path = tmp_path / "obras.jsonl"
    shutil.copy(EXAMPLES / "obras-pt.jsonl", path)
    return path


def run(*arguments):
    return runner.invoke(app, [str(argument) for argument in arguments])


def test_scan_terminal(portuguese):
    result = run("scan", portuguese, "--top", "3")
    assert result.exit_code == 0, result.output
    assert "40 sections" in result.output
    assert "Phrase families" in result.output


def test_scan_json_to_file_and_redact(portuguese, tmp_path):
    out = tmp_path / "report.json"
    result = run("scan", portuguese, "--format", "json", "--out", out, "--redact")
    assert result.exit_code == 0, result.output
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["section_count"] == 40
    assert "hard_text" not in data["sections"][0]


def test_scan_json_to_stdout(portuguese):
    result = run("scan", portuguese, "--format", "json")
    assert json.loads(result.stdout)["threshold"] == 8


def test_scan_can_cap_the_flagged_share(portuguese):
    result = run("scan", portuguese, "--format", "json", "--max-flagged-share", "0.25")
    assert result.exit_code == 0, result.output
    assert "raised to 9" in result.output
    assert json.loads(result.stdout)["threshold_reason"].startswith("capped:")
    assert run("scan", portuguese, "--max-flagged-share", "most").exit_code == 1


def test_scan_without_a_template_flags_nothing(tmp_path):
    path = tmp_path / "plain.jsonl"
    generator = random.Random(0)
    vocabulary = [f"w{index:02d}x" for index in range(60)]
    weights = [1 / (index + 1) for index in range(60)]
    rows = [{"text": " ".join(generator.choices(vocabulary, weights, k=12))} for _ in range(60)]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    result = run("scan", path, "--format", "json")
    assert result.exit_code == 0, result.output
    assert "no repeated template found" in result.output
    data = json.loads(result.stdout)
    assert data["threshold_reason"].startswith("auto: no template found")
    assert data["mean_share"] == 0
    gate_off = json.loads(run("scan", path, "--format", "json", "--min-prominence", "off").stdout)
    assert gate_off["mean_share"] > 0


def test_scan_fail_above_exits_with_three(portuguese):
    assert run("scan", portuguese, "--fail-above", "0.05").exit_code == 3
    assert run("scan", portuguese, "--fail-above", "0.9").exit_code == 0


def test_wrong_usage_exits_with_two(portuguese):
    assert run("scan", portuguese, "--format", "pdf").exit_code == 2
    assert run("search", portuguese, "q", "--preview", "both").exit_code == 2
    assert run("scan").exit_code == 2


def test_errors_exit_with_one(tmp_path):
    result = run("scan", tmp_path / "missing.jsonl")
    assert result.exit_code == 1
    assert "does not exist" in result.output


def test_fit_then_reuse_model(portuguese, tmp_path):
    model = tmp_path / "model.deboil"
    assert run("fit", portuguese, "--model", model).exit_code == 0
    assert Deboil.load(model).threshold == 8
    result = run("scan", portuguese, "--model", model, "--format", "json")
    assert json.loads(result.stdout)["threshold"] == 8


def test_clean_to_jsonl(portuguese, tmp_path):
    out = tmp_path / "clean.jsonl"
    assert run("clean", portuguese, "--out", out).exit_code == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 40
    penalty = rows[32]
    assert set(penalty) == {"id", "text", "hard_text", "share", "spans"}
    assert penalty["hard_text"] == "andaimes"


def test_clean_to_folder(portuguese, tmp_path):
    out = tmp_path / "clean"
    assert run("clean", portuguese, "--out", out, "--split", "none").exit_code == 0
    files = sorted(out.iterdir())
    assert len(files) == 40
    assert files[0].name.startswith("00000_rule_0")


def test_search_compare(portuguese):
    result = run(
        "search", portuguese, "qual a coima se o empreiteiro não verificar as andaimes", "--compare"
    )
    assert result.exit_code == 0, result.output
    assert "plain BM25" in result.output
    assert "deboil (soft)" in result.output
    assert "boilerplate" in result.output


def test_search_scores_whole_documents(tmp_path):
    from tests.test_bm25 import template_contracts

    sections, documents = template_contracts()
    for party in dict.fromkeys(documents):
        body = [text for text, name in zip(sections, documents, strict=True) if name == party]
        (tmp_path / f"{party.lower()}.txt").write_text("\n\n".join(body), encoding="utf-8")
    query = "how many days written notice to end the Dunmore agreement"
    common = ("search", tmp_path, query, "--split", "paragraph", "-k", "1", "--templates")
    with_documents = run(*common, "--compare")
    assert with_documents.exit_code == 0, with_documents.output
    assert with_documents.output.count("dunmore.txt") == 2
    sections_only = run(*common, "--compare", "--document-weight", "0")
    assert sections_only.exit_code == 0, sections_only.output
    assert "acme.txt" in sections_only.output
    without_templates = run(*common[:-1], "--compare")
    assert without_templates.exit_code == 0, without_templates.output
    assert "acme.txt" in without_templates.output


def test_search_original_preview_with_protect(portuguese):
    result = run("search", portuguese, "andaimes", "--preview", "original", "--protect", "pt-law")
    assert result.exit_code == 0, result.output
    assert "O empreiteiro" in result.output


def test_small_collection_warns(tmp_path):
    path = tmp_path / "few.jsonl"
    rows = [{"text": f"the shared clause applies here to item {number}"} for number in range(6)]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    result = run("fit", path, "--model", tmp_path / "m.deboil")
    assert result.exit_code == 0
    assert "only 6 sections" in result.output


def test_allow_creates_and_extends_a_pack(tmp_path):
    pack = tmp_path / "mine.yaml"
    assert run("allow", "ordem de trabalhos", "--pack", pack).exit_code == 0
    assert run("allow", "ordem de trabalhos", "--pack", pack).exit_code == 0
    assert run("allow", "livro de obra", "--pack", pack).exit_code == 0
    data = yaml.safe_load(pack.read_text(encoding="utf-8"))
    assert data == {"name": "mine", "version": 1, "allow": ["ordem de trabalhos", "livro de obra"]}


def test_allow_rejects_a_file_that_is_not_a_pack(tmp_path):
    pack = tmp_path / "list.yaml"
    pack.write_text("- a\n- b\n", encoding="utf-8")
    assert run("allow", "phrase", "--pack", pack).exit_code == 1


def test_packs_lists_builtin_packs():
    result = run("packs")
    assert result.exit_code == 0
    assert "generic" in result.output
    assert "pt-law" in result.output


def test_scan_html(portuguese, tmp_path):
    out = tmp_path / "report.html"
    result = run("scan", portuguese, "--format", "html", "--out", out)
    assert result.exit_code == 0, result.output
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert run("scan", portuguese, "--format", "html").exit_code == 2


def test_count_by_document(portuguese):
    result = run("scan", portuguese, "--count-by", "document", "--format", "json")
    assert result.exit_code == 0, result.output
    assert "documents" in json.loads(result.stdout)["threshold_reason"]
    assert run("scan", portuguese, "--count-by", "page").exit_code == 1


def test_reusing_a_model_on_new_data_warns(portuguese, tmp_path):
    model = tmp_path / "model.deboil"
    assert run("fit", portuguese, "--model", model).exit_code == 0
    chinese = tmp_path / "dams.jsonl"
    shutil.copy(EXAMPLES / "dams-zh.jsonl", chinese)
    result = run("scan", chinese, "--model", model)
    assert result.exit_code == 0, result.output
    assert "40 new sections since fit() on 40" in result.output


def test_templates_flag_skips_the_template_check(tmp_path):
    path = tmp_path / "plain.jsonl"
    generator = random.Random(0)
    vocabulary = [f"w{index:02d}x" for index in range(60)]
    weights = [1 / (index + 1) for index in range(60)]
    rows = [{"text": " ".join(generator.choices(vocabulary, weights, k=12))} for _ in range(60)]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    result = run("scan", path, "--format", "json", "--templates")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["mean_share"] > 0


def test_diff_shows_added_passages_for_one_lease():
    leases = EXAMPLES / "leases"
    result = run("diff", leases, "--split", "heading", "--templates", "--document", "lease-02.md")
    assert result.exit_code == 0, result.output
    assert "lease-02.md" in result.output
    assert "Omar Haddad" in result.output
    assert "lease-01.md" not in result.output


def test_diff_json_and_unknown_document():
    leases = EXAMPLES / "leases"
    result = run("diff", leases, "--split", "heading", "--templates", "--format", "json")
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert len(data) == 28
    first = data[0]["added"][0]
    assert set(first) == {"section", "start", "end", "text"}
    missing = run("diff", leases, "--document", "nope.md")
    assert missing.exit_code == 1
    assert "nope.md" in missing.output


def test_keys_lists_each_file(portuguese):
    result = run("keys", EXAMPLES / "leases", "--split", "heading")
    assert result.exit_code == 0, result.output
    assert "lease-01.md" in result.output
    assert "Mei Lin" in result.output
    data = json.loads(run("keys", portuguese, "--format", "json", "--count", "2").output)
    assert len(data) == 40
    assert all(len(phrases) <= 2 for phrases in data.values())
