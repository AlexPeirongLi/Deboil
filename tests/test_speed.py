import random
import time
import warnings

import pytest

from deboil import Deboil, SoftBM25

WORDS = [
    "contract", "party", "notice", "term", "payment", "clause", "liability",
    "service", "supplier", "customer", "agreement", "period", "obligation",
    "breach", "remedy", "schedule", "annex", "delivery", "invoice", "tax",
]  # fmt: skip
TEMPLATE = "This agreement is governed by the laws in force and any dispute shall be settled. "


@pytest.mark.speed
def test_ten_thousand_sections_fit_and_index_in_under_ten_seconds():
    generator = random.Random(0)
    sections = [
        (TEMPLATE if number % 3 == 0 else "") + " ".join(generator.choice(WORDS) for _ in range(40))
        for number in range(10_000)
    ]
    started = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the default cap may raise the threshold here
        model = Deboil().fit(sections)
    SoftBM25(model).index(sections)
    assert time.perf_counter() - started < 10
