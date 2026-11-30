"""Tests for customer normalization, Indic transliteration, and fuzzy/ambiguous matching."""

from __future__ import annotations

import pytest

from database import Customer
from utils import normalize_name, resolve_customer


def _customers() -> list[Customer]:
    names = ["Suresh", "Suresh Kumar", "Ravi Sharma", "Meena Devi", "Lakshmi"]
    return [
        Customer(
            id=f"c_{i}",
            shop_id="shop_1",
            name=name,
            name_normalized=normalize_name(name),
            phone=None,
            created_at="2026-01-01T10:00:00+05:30",
        )
        for i, name in enumerate(names, start=1)
    ]


def test_ambiguous_name_returns_picker_candidates() -> None:
    res = resolve_customer("Suresh", _customers())
    assert res.status == "AMBIGUOUS"
    assert res.selected is None
    matched_names = [m.customer.name for m in res.matches]
    assert "Suresh" in matched_names
    assert "Suresh Kumar" in matched_names


def test_full_name_disambiguates_cleanly() -> None:
    res = resolve_customer("Suresh Kumar", _customers())
    assert res.status == "EXACT"
    assert res.selected is not None
    assert res.selected.name == "Suresh Kumar"


@pytest.mark.parametrize(
    ("indic_name", "expected_target"),
    [
        ("सुरेश", "Suresh"),
        ("சுரேஷ்", "Suresh"),
        ("సురేష్", "Suresh"),
        ("ಸುರೇಶ್", "Suresh"),
        ("സുരേഷ്", "Suresh"),
    ],
)
def test_transliterated_suresh_matches_ambiguous_suresh_candidates(
    indic_name: str, expected_target: str
) -> None:
    res = resolve_customer(indic_name, _customers())
    assert res.status == "AMBIGUOUS"
    matched_names = [m.customer.name for m in res.matches]
    assert expected_target in matched_names


@pytest.mark.parametrize(
    ("query", "expected_name"),
    [
        ("रवि", "Ravi Sharma"),
        ("ரவி", "Ravi Sharma"),
        ("लक्ष्मी", "Lakshmi"),
        ("Lakshmi", "Lakshmi"),
    ],
)
def test_transliterated_unique_names_resolve(query: str, expected_name: str) -> None:
    res = resolve_customer(query, _customers())
    assert res.status in ("EXACT", "SUGGESTED")
    assert res.selected is not None
    assert res.selected.name == expected_name


def test_fuzzy_and_missing_customer() -> None:
    # Minor typo
    res_typo = resolve_customer("Lakshmmi", _customers())
    assert res_typo.selected is not None
    assert res_typo.selected.name == "Lakshmi"

    # Completely unknown
    res_none = resolve_customer("Zafarullah", _customers())
    assert res_none.status == "NONE"
    assert res_none.selected is None
