import json
import random
import warnings

import pytest
from typer.testing import CliRunner

from deboil import DeboilError, DeboilWarning, Example, choose_mode, guess_mode
from deboil.choose import decide, read_examples
from deboil.cli import app

CLAUSES = [
    "The Receiving Party shall hold all Confidential Information in strict confidence and "
    "shall not disclose it to any third party without prior written consent",
    "Upon termination of this Agreement the Receiving Party shall promptly return or destroy "
    "all documents containing Confidential Information and certify such destruction in writing",
    "This Agreement shall be governed by and construed in accordance with the laws of the "
    "State and the parties submit to the exclusive jurisdiction of its courts",
    "Nothing in this Agreement grants the Receiving Party any licence or right in respect of "
    "the Confidential Information except as expressly set out herein",
    "The obligations of confidentiality shall survive the termination of this Agreement for "
    "a period of years from the date of disclosure",
]


def look_alike_agreements(count=30):
    """Agreements copied from one template; the party is named in the first and last clause."""
    generator = random.Random(0)
    filler = ["shall", "party", "agreement", "notice", "term", "written"]
    sections, ids, documents, examples = [], [], [], []
    for number in range(count):
        name = f"company{chr(97 + number // 5)}{chr(97 + number % 5)}"
        document = f"{name}.txt"
        for clause_number, clause in enumerate(CLAUSES, 1):
            party = ""
            if clause_number == 1:
                party = f" between {name} and the counterparty"
            elif clause_number == len(CLAUSES):
                party = f" signed for {name}"
            sections.append(f"{clause}{party} {' '.join(generator.sample(filler, 2))}")
            ids.append(f"{document}#{clause_number}")
            documents.append(document)
        examples.append(
            Example(
                f"Does the agreement with {name} require the receiving party to return or "
                "destroy confidential information upon termination?",
                (f"{document}#2",),
            )
        )
    return sections, ids, documents, examples


def test_decide_needs_a_gain_above_one_standard_error():
    assert decide([0.5, 0.5, 0.0]) == "templates"
    assert decide([0.5, 0.5, 0.5]) == "templates"
    assert decide([0.5, 0.0, 0.0]) == "plain"
    assert decide([1.0, -0.9, 0.1, -0.1]) == "plain"
    assert decide([0.1, 0.1, 0.1, -1.0]) == "plain"
    assert decide([0.0, 0.0, 0.0]) == "plain"
    assert decide([1.0]) == "plain"
    assert decide([]) == "plain"


def test_template_mode_wins_on_look_alike_agreements():
    sections, ids, documents, examples = look_alike_agreements()
    with pytest.warns(DeboilWarning, match="only 30 examples"):
        choice = choose_mode(sections, examples, ids=ids, documents=documents, k=3)
    assert choice.mode == "templates"
    assert choice.templates_score > choice.plain_score
    assert choice.wins + choice.losses + choice.ties == len(examples)
    assert choice.reason.startswith("use template mode")


def test_document_names_count_as_answers():
    sections, ids, documents, examples = look_alike_agreements()
    by_document = [
        Example(example.question, (example.relevant[0].split("#")[0],)) for example in examples
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeboilWarning)
        choice = choose_mode(sections, by_document, ids=ids, documents=documents, k=3)
    assert choice.templates_score == 1.0


def test_identical_modes_keep_plain_search():
    sections, ids, _, examples = look_alike_agreements()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeboilWarning)
        choice = choose_mode(sections, examples[:3], ids=ids, k=len(sections))
    assert choice.mode == "plain"
    assert choice.ties == 3
    assert choice.reason.startswith("keep plain search")


def test_bad_examples_are_rejected():
    sections, ids, _, examples = look_alike_agreements()
    with pytest.raises(DeboilError, match="at least one"):
        choose_mode(sections, [], ids=ids)
    with pytest.raises(DeboilError, match="unknown"):
        choose_mode(sections, [Example("question", ("missing.txt",))], ids=ids)
    with pytest.raises(DeboilError, match="ids for"):
        choose_mode(sections, examples, ids=ids[:3])
    with pytest.raises(DeboilError, match="k must be"):
        choose_mode(sections, examples, ids=ids, k=0)


def test_read_examples(tmp_path):
    path = tmp_path / "examples.jsonl"
    path.write_text(
        '{"question": "one?", "relevant": ["a", "b"]}\n\n{"question": "two?", "relevant": "c"}\n',
        encoding="utf-8",
    )
    assert read_examples(path) == [Example("one?", ("a", "b")), Example("two?", ("c",))]
    path.write_text('{"question": "no answers", "relevant": []}\n', encoding="utf-8")
    with pytest.raises(DeboilError, match="relevant"):
        read_examples(path)
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(DeboilError, match="invalid JSON"):
        read_examples(path)


def test_check_command(tmp_path):
    sections, _, documents, examples = look_alike_agreements()
    folder = tmp_path / "agreements"
    folder.mkdir()
    texts: dict[str, list[str]] = {}
    for section, document in zip(sections, documents, strict=True):
        texts.setdefault(document, []).append(section)
    for document, parts in texts.items():
        (folder / document).write_text("\n\n".join(parts), encoding="utf-8")
    example_path = tmp_path / "examples.jsonl"
    example_path.write_text(
        "\n".join(
            json.dumps({"question": example.question, "relevant": list(example.relevant)})
            for example in examples
        ),
        encoding="utf-8",
    )
    arguments = ["--examples", str(example_path), "--split", "paragraph", "-k", "3"]
    result = CliRunner().invoke(app, ["check", str(folder), *arguments])
    assert result.exit_code == 0, result.output
    assert "Use --templates" in result.output
    missing_path = str(tmp_path / "none.jsonl")
    missing = CliRunner().invoke(app, ["check", str(folder), "--examples", missing_path])
    assert missing.exit_code == 1


@pytest.mark.filterwarnings("ignore:only \\d+ questions")
def test_guess_mode_reads_whether_questions_name_a_document():
    sections, _, documents, examples = look_alike_agreements()
    named = [example.question for example in examples]
    guess = guess_mode(sections, documents, named)
    assert guess.mode == "templates"
    assert guess.naming_rate == 1.0
    assert guess.reason.startswith("try template mode")
    unnamed = ["Must confidential information be returned after termination?"] * 10
    assert guess_mode(sections, documents, unnamed).mode == "plain"


@pytest.mark.filterwarnings("ignore:only \\d+ questions")
def test_guess_mode_ignores_rare_words_that_point_to_one_passage():
    sections, _, documents, _ = look_alike_agreements()
    sections[7] += " including the zeppelin hangar"
    questions = ["Is the zeppelin hangar confidential?"] * 10
    assert guess_mode(sections, documents, questions).naming_rate == 0.0
    sections[8] += " and the zeppelin hangar"
    assert guess_mode(sections, documents, questions).naming_rate == 1.0


@pytest.mark.filterwarnings("ignore:only \\d+ questions")
@pytest.mark.filterwarnings("ignore:only \\d+ questions")
def test_guess_mode_counts_chinese_character_pairs():
    sections = [f"{party}公司保密协议第{number}条" for party in "甲乙丙" for number in "一二"]
    documents = [f"{party}.txt" for party in "甲乙丙" for _ in range(2)]
    guess = guess_mode(sections, documents, ["甲公司的协议如何规定？"])
    assert guess.naming_rate == 1.0
    assert guess_mode(sections, documents, ["保密协议如何规定？"]).naming_rate == 0.0


@pytest.mark.filterwarnings("ignore:only \\d+ questions")
def test_guess_mode_needs_documents_with_several_sections():
    sections, ids, _, examples = look_alike_agreements()
    guess = guess_mode(sections, ids, [example.question for example in examples])
    assert guess.mode == "plain"
    assert guess.reason.startswith("keep plain search")
    with pytest.raises(DeboilError, match="at least one"):
        guess_mode(sections, ids, [])


def test_guess_mode_warns_with_few_questions():
    sections, _, documents, examples = look_alike_agreements()
    questions = [example.question for example in examples]
    with pytest.warns(DeboilWarning, match="only 30 questions"):
        guess_mode(sections, documents, questions)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeboilWarning)
        guess_mode(sections, documents, questions * 2)


@pytest.mark.filterwarnings("ignore:only \\d+ questions")
def test_check_command_with_questions_only(tmp_path):
    sections, _, documents, examples = look_alike_agreements()
    folder = tmp_path / "agreements"
    folder.mkdir()
    texts: dict[str, list[str]] = {}
    for section, document in zip(sections, documents, strict=True):
        texts.setdefault(document, []).append(section)
    for document, parts in texts.items():
        (folder / document).write_text("\n\n".join(parts), encoding="utf-8")
    question_path = tmp_path / "questions.txt"
    question_path.write_text("\n".join(example.question for example in examples), encoding="utf-8")
    arguments = ["--questions", str(question_path), "--split", "paragraph"]
    result = CliRunner().invoke(app, ["check", str(folder), *arguments])
    assert result.exit_code == 0, result.output
    assert "Try --templates" in result.output
    neither = CliRunner().invoke(app, ["check", str(folder)])
    assert neither.exit_code == 2
