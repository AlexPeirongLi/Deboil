import pytest

from deboil import Config, DeboilError


def test_defaults_follow_the_design():
    config = Config()
    assert config.ngram_length == 6
    assert config.min_share == "auto"
    assert config.min_sections == 20
    assert config.cover_threshold == 0.8
    assert config.protect == ["generic"]
    assert config.allow == []


@pytest.mark.parametrize(
    "settings",
    [
        {"ngram_length": 1},
        {"min_share": 0},
        {"min_share": 1.5},
        {"min_share": "often"},
        {"min_sections": 0},
        {"cover_threshold": 0},
        {"protect": "generic"},
        {"allow": "phrase"},
    ],
)
def test_invalid_settings_are_rejected(settings):
    with pytest.raises(DeboilError):
        Config(**settings)


def test_valid_fixed_share():
    assert Config(min_share=0.15).min_share == 0.15
