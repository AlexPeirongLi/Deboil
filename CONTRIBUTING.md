# Contributing

Thanks for helping. Bug reports, rule packs for new legal systems and benchmark
results on public data are especially welcome.

## Set up

```bash
git clone https://github.com/AlexPeirongLi/deboil
cd deboil
pip install -e ".[dev]"
pytest
```

Before you open a pull request:

```bash
ruff check . && ruff format --check . && mypy && pytest
```

CI runs the same checks on Python 3.11 to 3.14 on Linux, macOS and Windows,
with a 90% coverage floor for the core package.

## Ground rules

- **Public or self-written data only.** Never commit dataset text or anything you
  may not share. Benchmark loaders download from the original source.
- **Four core dependencies.** numpy, regex, PyYAML and Typer. Anything else goes
  into an extra.
- **Same input, same output.** No randomness without a fixed seed.
- **Tests with every change.** Golden tests in `tests/test_golden.py` pin the
  toy-set results; if a change moves them, explain why in the pull request.

## Writing a rule pack

1. Copy `src/deboil/rulepacks/pt-law.yaml` and rename it, for example
   `de-law.yaml`.
2. Put identifiers (law numbers, article references, standard codes) under
   `protect`, and amounts, dates and durations under `atomic`. Amounts must
   never be in `protect`.
3. Give each rule a few `examples`; each must match the whole pattern.
4. Add `tests.should_match` sentences and at least one `should_not_match`
   sentence with an amount.
5. Run `pytest tests/test_protect.py`; every built-in pack is loaded and checked
   there.

The [rule pack docs](docs/rule-packs.md) describe every key.
