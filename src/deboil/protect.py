"""Rule packs: YAML files that say what must never be hidden.

A pack has these keys (all but ``name`` are optional):

- ``protect``: rules for text that is never hidden (standard codes, article and law
  references). Amounts must never be here.
- ``atomic``: rules for text that is hidden only as a whole unit (amounts, dates).
- ``split``: rules for where a new section starts (used by the CLI's
  ``--split article``).
- ``allow``: phrases that are never hidden.
- ``tests``: ``should_match`` strings must be found by a ``protect`` or ``atomic``
  rule; ``should_not_match`` strings must not be found by any ``protect`` rule.

Rules run on NFKC text, so patterns, examples and tests are NFKC-normalised when
the pack loads ("n.º" becomes "n.o"). Every pattern must compile and every rule
example must match in full, else RulePackError. Load order: generic, then built-in
packs, then files.
"""

from __future__ import annotations

import unicodedata
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import regex
import yaml

from deboil.errors import RulePackError

GENERIC_PACK = "generic"
PACK_KEYS = frozenset(
    {"name", "version", "languages", "description", "protect", "atomic", "split", "allow", "tests"}
)
RULE_KEYS = frozenset({"name", "pattern", "examples", "description"})
TEST_KEYS = frozenset({"should_match", "should_not_match"})
# Strings that a protect rule must not match: amounts are hidden as a whole or not at
# all, never protected (prototype bug 2).
AMOUNT_PROBES = (
    "2000 euros",
    "20 000 €",
    "1.500,00 €",
    "$1,000",
    "USD 1,000.00",
    "£250",
    "¥5000",
    "5000元",
    "一万元",
    "五万元以下的罚款",
)


class RulePackWarning(UserWarning):
    """A rule pack loaded, but something in it looks wrong."""


@dataclass(frozen=True)
class Rule:
    """One named pattern from a rule pack."""

    name: str
    pattern: regex.Pattern[str]
    examples: tuple[str, ...] = ()


@dataclass(frozen=True)
class RulePack:
    """One loaded and checked rule pack."""

    name: str
    version: int
    languages: tuple[str, ...]
    description: str
    protect: tuple[Rule, ...]
    atomic: tuple[Rule, ...]
    split: tuple[Rule, ...]
    allow: tuple[str, ...]
    source: str


@dataclass(frozen=True)
class RuleSet:
    """Several rule packs combined, in load order."""

    packs: tuple[RulePack, ...] = ()

    @property
    def protect(self) -> tuple[Rule, ...]:
        return tuple(rule for pack in self.packs for rule in pack.protect)

    @property
    def atomic(self) -> tuple[Rule, ...]:
        return tuple(rule for pack in self.packs for rule in pack.atomic)

    @property
    def split(self) -> tuple[Rule, ...]:
        return tuple(rule for pack in self.packs for rule in pack.split)

    @property
    def allow(self) -> tuple[str, ...]:
        return tuple(phrase for pack in self.packs for phrase in pack.allow)


def builtin_pack_names() -> list[str]:
    """Names of the rule packs that ship with deboil."""
    folder = resources.files("deboil").joinpath("rulepacks")
    return sorted(
        entry.name.removesuffix(".yaml")
        for entry in folder.iterdir()
        if entry.name.endswith(".yaml")
    )


def is_file_reference(name: str) -> bool:
    """True if ``name`` points to a YAML file rather than a built-in pack."""
    return name.endswith((".yaml", ".yml")) or "/" in name or "\\" in name


def read_pack_text(name: str) -> tuple[str, str]:
    """Return the YAML text of a pack and a description of where it came from."""
    if is_file_reference(name):
        path = Path(name)
        try:
            return path.read_text(encoding="utf-8-sig"), str(path)
        except OSError as error:
            raise RulePackError(f"cannot read rule pack file {name!r}: {error}") from error
    if name not in builtin_pack_names():
        known = ", ".join(builtin_pack_names())
        raise RulePackError(f"unknown rule pack {name!r}; built-in packs: {known}")
    resource = resources.files("deboil").joinpath("rulepacks", f"{name}.yaml")
    return resource.read_text(encoding="utf-8"), f"built-in:{name}"


def load_rulepack(name: str) -> RulePack:
    """Load and check one rule pack, by built-in name or file path."""
    text, source = read_pack_text(name)
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise RulePackError(f"{source}: invalid YAML: {error}") from error
    return parse_rulepack(data, source)


def parse_rulepack(data: Any, source: str) -> RulePack:
    """Build a RulePack from parsed YAML and run every check on it."""
    if not isinstance(data, dict):
        raise RulePackError(f"{source}: a rule pack must be a mapping")
    _check_keys(data, PACK_KEYS, source)
    name = data.get("name")
    if not isinstance(name, str) or not name:
        raise RulePackError(f"{source}: missing 'name'")
    label = f"{source} ({name})"
    version = data.get("version", 1)
    if not isinstance(version, int):
        raise RulePackError(f"{label}: 'version' must be an integer")
    pack = RulePack(
        name=name,
        version=version,
        languages=tuple(_string_list(data.get("languages", []), "languages", label)),
        description=str(data.get("description", "")),
        protect=_parse_rules(data.get("protect", []), "protect", label),
        atomic=_parse_rules(data.get("atomic", []), "atomic", label),
        split=_parse_rules(data.get("split", []), "split", label),
        allow=tuple(_string_list(data.get("allow", []), "allow", label)),
        source=source,
    )
    _run_pack_tests(pack, data.get("tests", {}), label)
    _warn_about_protected_amounts(pack, label)
    return pack


def load_rulepacks(names: Iterable[str]) -> RuleSet:
    """Load several packs in load order: generic, built-in packs, then files.

    Within each group the given order is kept; repeated names load once.
    """
    unique = list(dict.fromkeys(names))
    generic = [name for name in unique if name == GENERIC_PACK]
    builtin = [name for name in unique if name != GENERIC_PACK and not is_file_reference(name)]
    files = [name for name in unique if is_file_reference(name)]
    return RuleSet(tuple(load_rulepack(name) for name in generic + builtin + files))


def _check_keys(data: dict[str, Any], allowed: frozenset[str], label: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise RulePackError(f"{label}: unknown keys {unknown}; allowed: {sorted(allowed)}")


def _nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _string_list(value: Any, key: str, label: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise RulePackError(f"{label}: '{key}' must be a list of strings")
    return [_nfkc(item) for item in value]


def _parse_rules(value: Any, kind: str, label: str) -> tuple[Rule, ...]:
    if not isinstance(value, list):
        raise RulePackError(f"{label}: '{kind}' must be a list of rules")
    rules: list[Rule] = []
    for entry in value:
        if not isinstance(entry, dict):
            raise RulePackError(f"{label}: every '{kind}' rule must be a mapping")
        _check_keys(entry, RULE_KEYS, f"{label}/{kind}")
        rule_name = entry.get("name")
        source_pattern = entry.get("pattern")
        if not isinstance(rule_name, str) or not isinstance(source_pattern, str):
            raise RulePackError(f"{label}: every '{kind}' rule needs a 'name' and a 'pattern'")
        where = f"{label}/{kind}/{rule_name}"
        try:
            pattern = regex.compile(_nfkc(source_pattern))
        except regex.error as error:
            raise RulePackError(f"{where}: pattern does not compile: {error}") from error
        if pattern.fullmatch("") is not None:
            raise RulePackError(f"{where}: pattern matches the empty string")
        examples = _string_list(entry.get("examples", []), "examples", where)
        for example in examples:
            if pattern.fullmatch(example) is None:
                raise RulePackError(f"{where}: example {example!r} does not match the pattern")
        rules.append(Rule(rule_name, pattern, tuple(examples)))
    return tuple(rules)


def _run_pack_tests(pack: RulePack, tests: Any, label: str) -> None:
    if not isinstance(tests, dict):
        raise RulePackError(f"{label}: 'tests' must be a mapping")
    _check_keys(tests, TEST_KEYS, f"{label}/tests")
    finders = pack.protect + pack.atomic
    for text in _string_list(tests.get("should_match", []), "tests.should_match", label):
        if not _any_rule_finds(finders, text):
            raise RulePackError(f"{label}: test {text!r} should match a protect or atomic rule")
    for text in _string_list(tests.get("should_not_match", []), "tests.should_not_match", label):
        if _any_rule_finds(pack.protect, text):
            raise RulePackError(f"{label}: test {text!r} must not match any protect rule")


def _any_rule_finds(rules: Sequence[Rule], text: str) -> bool:
    return any(rule.pattern.search(text) is not None for rule in rules)


def _warn_about_protected_amounts(pack: RulePack, label: str) -> None:
    for rule in pack.protect:
        for probe in AMOUNT_PROBES:
            match = rule.pattern.search(probe)
            if match is not None and regex.search(r"[\d一二三四五六七八九十百千万]", match.group()):
                warnings.warn(
                    f"{label}/protect/{rule.name} matches the amount {probe!r}; amounts belong "
                    "in 'atomic', not 'protect'",
                    RulePackWarning,
                    stacklevel=4,
                )
                break
