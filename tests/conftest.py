import pytest

from deboil import Deboil
from tests.data import toy_chinese, toy_portuguese


@pytest.fixture(scope="session")
def chinese_model() -> Deboil:
    return Deboil(max_flagged_share=None).fit(toy_chinese.sections)


@pytest.fixture(scope="session")
def portuguese_model() -> Deboil:
    return Deboil(max_flagged_share=None).fit(toy_portuguese.sections)
