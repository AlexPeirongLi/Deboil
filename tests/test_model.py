import json
import random

import pytest

from deboil import (
    Config,
    Deboil,
    DeboilError,
    DeboilWarning,
    ModelVersionError,
    NotFittedError,
    TooFewSectionsError,
    hard_text,
)
from tests.data import toy_chinese, toy_portuguese


def test_invalid_override_is_rejected():
    with pytest.raises(DeboilError):
        Deboil(min_share=2)


def test_unknown_override_is_rejected():
    with pytest.raises(DeboilError, match="unknown settings"):
        Deboil(ngram=5)


def test_overrides_do_not_change_the_given_config():
    config = Config()
    Deboil(config, cover_threshold=0.6)
    assert config.cover_threshold == 0.8


def test_too_few_sections():
    with pytest.raises(TooFewSectionsError):
        Deboil().fit(["a", "b", "c", "d"])


def test_warns_below_min_sections():
    with pytest.warns(DeboilWarning, match="only 8 sections"):
        Deboil().fit(toy_chinese.sections[:8])


def test_single_string_is_rejected():
    with pytest.raises(DeboilError, match="not a single string"):
        Deboil().fit("one long text")
    with pytest.raises(DeboilError, match="not a single string"):
        Deboil().fit(toy_chinese.sections).transform("one long text")


def test_use_before_fit():
    model = Deboil()
    assert not model.is_fitted
    with pytest.raises(NotFittedError):
        model.transform(["text"])
    with pytest.raises(NotFittedError):
        _ = model.threshold


def test_fit_finds_the_shared_penalty(chinese_model):
    assert chinese_model.threshold == 8
    assert "exactly 8 sections" in chinese_model.threshold_reason
    masks = chinese_model.transform(toy_chinese.sections)
    assert all(mask.boilerplate_share > 0.5 for mask in masks[:8])
    assert all(mask.boilerplate_share == 0 for mask in masks[8:])


def test_transform_works_on_new_sections(chinese_model):
    new = toy_chinese.penalty_sentence + "施工单位未编制专项方案。"
    mask = chinese_model.transform([new])[0]
    assert mask.hard_text() == "施工单位未编制专项方案。"


def test_hard_text_helper(chinese_model):
    assert hard_text(chinese_model, toy_chinese.sections[:1]) == [
        "施工单位未按规定设置安全防护设施。"
    ]


def test_save_and_load_give_identical_masks(tmp_path, portuguese_model):
    path = tmp_path / "model.json"
    portuguese_model.save(path)
    again = Deboil.load(path)
    sections = toy_portuguese.sections
    assert again.transform(sections) == portuguese_model.transform(sections)
    assert again.threshold_reason == portuguese_model.threshold_reason
    assert again.fingerprint() == portuguese_model.fingerprint()


def test_model_file_is_deterministic(tmp_path):
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    Deboil().fit(toy_chinese.sections).save(first)
    Deboil().fit(toy_chinese.sections).save(second)
    assert first.read_bytes() == second.read_bytes()


def test_model_file_records_schema_version(tmp_path, chinese_model):
    path = tmp_path / "model.json"
    chinese_model.save(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert data["config"]["protect"] == ["generic"]


def test_newer_schema_is_refused(tmp_path, chinese_model):
    data = chinese_model.to_dict()
    data["schema_version"] = 99
    path = tmp_path / "model.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ModelVersionError, match="schema 99"):
        Deboil.load(path)


@pytest.mark.parametrize(
    "content", ["not json", "{}", '{"schema_version": 1}', '{"schema_version": 1, "config": 3}']
)
def test_broken_model_files(tmp_path, content):
    path = tmp_path / "model.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(DeboilError):
        Deboil.load(path)


def test_fixed_min_share():
    model = Deboil(min_share=0.5).fit(toy_portuguese.sections)
    assert model.threshold == 20
    assert model.boilerplate == ()


def test_document_ids_must_match_sections():
    with pytest.raises(DeboilError, match="3 document ids for 16 sections"):
        Deboil().fit(toy_portuguese.sections[:16], ["a", "b", "c"])


def test_counting_by_document_ignores_one_document_repeating_itself():
    sections = toy_portuguese.sections
    by_section = Deboil().fit(sections)
    by_document = Deboil().fit(sections, ["one"] * len(sections))
    assert by_section.boilerplate
    assert by_document.boilerplate == ()


def test_no_new_data_warning_for_fitted_sections(portuguese_model):
    portuguese_model.transform(toy_portuguese.sections)
    portuguese_model.transform(toy_portuguese.sections[:5])


def test_warns_once_when_new_sections_pass_a_fifth_of_the_collection():
    model = Deboil().fit(toy_portuguese.sections)
    new = [f"Cláusula nova número {number}." for number in range(9)]
    model.transform(new[:8])
    with pytest.warns(DeboilWarning, match=r"9 new sections since fit\(\) on 40"):
        model.transform(new)
    model.transform(toy_chinese.sections)


def test_new_data_tracking_survives_save_and_load(tmp_path, portuguese_model):
    path = tmp_path / "model.deboil"
    portuguese_model.save(path)
    loaded = Deboil.load(path)
    loaded.transform(toy_portuguese.sections)
    with pytest.warns(DeboilWarning, match="refit"):
        loaded.transform(toy_chinese.sections)


def test_model_files_without_section_hashes_do_not_warn(portuguese_model):
    data = portuguese_model.to_dict()
    del data["fitted_sections"], data["section_hashes"]
    Deboil.from_dict(data).transform(toy_chinese.sections)


def test_malformed_section_hashes(portuguese_model):
    data = portuguese_model.to_dict()
    data["section_hashes"] = "abc"
    with pytest.raises(DeboilError, match="section_hashes"):
        Deboil.from_dict(data)


def test_save_reports_unwritable_paths(tmp_path, portuguese_model):
    with pytest.raises(DeboilError, match="cannot write model file"):
        portuguese_model.save(tmp_path / "missing" / "model.deboil")


def test_auto_threshold_can_be_capped():
    with pytest.warns(DeboilWarning, match="threshold 8 flagged 89% of tokens; raised to 9"):
        model = Deboil(max_flagged_share=0.25).fit(toy_portuguese.sections)
    assert model.threshold == 9
    assert model.threshold_reason.startswith("capped:")
    masks = model.transform(toy_portuguese.sections)
    share = sum(sum(mask.flags) for mask in masks) / sum(len(mask.flags) for mask in masks)
    assert share <= 0.25


def test_cap_is_off_by_default_and_is_saved(tmp_path):
    model = Deboil().fit(toy_portuguese.sections)
    assert model.threshold == 8
    path = tmp_path / "model.deboil"
    model.save(path)
    assert Deboil.load(path).config.max_flagged_share is None


def test_model_files_without_newer_settings_still_load(portuguese_model):
    data = portuguese_model.to_dict()
    del data["config"]["max_flagged_share"], data["config"]["min_prominence"]
    loaded = Deboil.from_dict(data).config
    assert (loaded.max_flagged_share, loaded.min_prominence) == (None, 2.0)


def test_template_peak_is_reported():
    model = Deboil().fit(toy_portuguese.sections)
    assert model.threshold_reason.startswith("auto: template peak")
    assert "prominence 3.0" in model.threshold_reason


def ordinary_wording():
    """Sections that share common words in a smooth spread, with no copied template."""
    generator = random.Random(0)
    vocabulary = [f"w{index:02d}x" for index in range(60)]
    weights = [1 / (index + 1) for index in range(60)]
    return [" ".join(generator.choices(vocabulary, weights, k=12)) for _ in range(60)]


def test_no_template_means_no_boilerplate():
    sections = ordinary_wording()
    with pytest.warns(DeboilWarning, match="no repeated template found"):
        model = Deboil().fit(sections)
    assert model.boilerplate == ()
    assert Deboil(min_prominence=None).fit(sections).boilerplate


@pytest.mark.parametrize("value", [0.5, "high"])
def test_invalid_min_prominence(value):
    with pytest.raises(DeboilError, match="min_prominence"):
        Deboil(min_prominence=value)


@pytest.mark.parametrize("value", [0, 1.5, "a lot"])
def test_invalid_max_flagged_share(value):
    with pytest.raises(DeboilError, match="max_flagged_share"):
        Deboil(max_flagged_share=value)


def test_template_preset_turns_off_the_checks():
    model = Deboil.for_templates(protect=["pt-law"])
    assert (model.config.min_prominence, model.config.max_flagged_share) == (None, None)
    assert model.config.protect == ["pt-law"]
    assert Deboil.for_templates().fit(ordinary_wording()).boilerplate
