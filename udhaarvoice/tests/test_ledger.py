"""Tests for append-only ledger, balances, reversals, overpayment, idempotency, and paise math."""

from __future__ import annotations

import sqlite3
from decimal import Decimal

import pytest

from database import SQLiteRepository, hash_pin, seed_demo_data, verify_pin
from ledger import (
    DuplicateTransactionError,
    InvalidAmountError,
    LedgerService,
    OverpaymentConfirmationRequiredError,
    ReversalError,
    SanityLimitExceededError,
)
from utils import format_inr, normalize_name, parse_rupees_to_paise


def _make_ledger() -> tuple[SQLiteRepository, LedgerService, str, str]:
    repo = SQLiteRepository(":memory:")
    shop = repo.create_shop("Test Kirana", hash_pin("1234"), language="en")
    ledger = LedgerService(repo)
    cust = ledger.add_customer(shop.id, "Suresh", "+919876543210")
    return repo, ledger, shop.id, cust.id


def test_paise_rounding_and_indian_formatting() -> None:
    assert parse_rupees_to_paise("240") == 24000
    assert parse_rupees_to_paise("₹1,18,000") == 11800000
    assert parse_rupees_to_paise(Decimal("12.345")) == 1235
    assert parse_rupees_to_paise(Decimal("12.344")) == 1234
    assert parse_rupees_to_paise("0.01") == 1
    assert parse_rupees_to_paise("२४०") == 24000

    assert format_inr(11800000) == "₹1,18,000"
    assert format_inr(24050) == "₹240.50"
    assert format_inr(500) == "₹5"
    assert format_inr(-24000) == "-₹240"


@pytest.mark.parametrize("bad_val", [0, -100, "-50", "0", "0.00", "abc", "", None, True, "NaN", "inf"])
def test_invalid_amounts_rejected(bad_val) -> None:
    _, ledger, shop_id, cust_id = _make_ledger()
    with pytest.raises(InvalidAmountError):
        ledger.add_credit(shop_id, cust_id, bad_val, "Bad entry")


def test_balances_and_multi_shop_isolation() -> None:
    repo, ledger, shop1_id, cust1_id = _make_ledger()
    shop2 = repo.create_shop("Second Shop", hash_pin("9999"), language="hi")
    cust2 = ledger.add_customer(shop2.id, "Suresh")

    ledger.add_credit(shop1_id, cust1_id, "240.50", "Rice")
    ledger.add_credit(shop1_id, cust1_id, "100", "Dal")
    ledger.record_payment(shop1_id, cust1_id, "140.50", "Cash")

    ledger.add_credit(shop2.id, cust2.id, "900", "Oil")

    assert ledger.get_customer_balance_paise(shop1_id, cust1_id) == 20000
    assert ledger.get_customer_balance_paise(shop2.id, cust2.id) == 90000


def test_overpayment_requires_extra_confirmation() -> None:
    _, ledger, shop_id, cust_id = _make_ledger()
    ledger.add_credit(shop_id, cust_id, "200", "Milk")

    with pytest.raises(OverpaymentConfirmationRequiredError):
        ledger.record_payment(shop_id, cust_id, "250", "Overpay attempt")

    assert ledger.get_customer_balance_paise(shop_id, cust_id) == 20000

    txn = ledger.record_payment(
        shop_id, cust_id, "250", "Advance payment", confirm_overpayment=True
    )
    assert txn.amount_paise == 25000
    assert ledger.get_customer_balance_paise(shop_id, cust_id) == -5000


def test_sanity_limit_requires_double_confirmation() -> None:
    _, ledger, shop_id, cust_id = _make_ledger()
    with pytest.raises(SanityLimitExceededError):
        ledger.add_credit(shop_id, cust_id, "55000", "Bulk order")

    txn = ledger.add_credit(shop_id, cust_id, "55000", "Bulk order", confirm_high_amount=True)
    assert txn.amount_paise == 5500000


def test_duplicate_idempotency_key_cannot_double_save() -> None:
    _, ledger, shop_id, cust_id = _make_ledger()
    key = "confirm_card_abc_123"
    first = ledger.add_credit(shop_id, cust_id, "240", "Sugar", idempotency_key=key)
    assert first.amount_paise == 24000

    with pytest.raises(DuplicateTransactionError):
        ledger.add_credit(shop_id, cust_id, "240", "Sugar", idempotency_key=key)

    assert ledger.get_customer_balance_paise(shop_id, cust_id) == 24000


def test_reversal_and_correction_is_append_only() -> None:
    repo, ledger, shop_id, cust_id = _make_ledger()
    orig = ledger.add_credit(shop_id, cust_id, "300", "Atta")
    assert ledger.get_customer_balance_paise(shop_id, cust_id) == 30000

    rev_txn, new_txn = ledger.reverse_and_correct(
        shop_id=shop_id,
        original_txn_id=orig.id,
        idempotency_key="corr_1",
        new_amount="210",
        new_description="Atta (corrected)",
        reason="Wrong amount",
    )
    assert rev_txn.type == "REVERSAL"
    assert rev_txn.reverses_txn_id == orig.id
    assert new_txn is not None
    assert new_txn.type == "CREDIT"
    assert new_txn.reverses_txn_id == orig.id
    assert new_txn.amount_paise == 21000

    assert ledger.get_customer_balance_paise(shop_id, cust_id) == 21000
    assert orig.id in repo.get_reversed_txn_ids(shop_id)

    # Cannot reverse an already reversed txn or a REVERSAL txn
    with pytest.raises(ReversalError):
        ledger.reverse_and_correct(shop_id, orig.id)
    with pytest.raises(ReversalError):
        ledger.reverse_and_correct(shop_id, rev_txn.id)

    # SQLite triggers enforce append-only at DB level
    conn = repo._connect()
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("UPDATE transactions SET amount_paise = 1 WHERE id = ?", (orig.id,))
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("DELETE FROM transactions WHERE id = ?", (orig.id,))


def test_pin_hashing_and_backup_restore() -> None:
    hashed = hash_pin("4321")
    assert verify_pin("4321", hashed) is True
    assert verify_pin("1234", hashed) is False

    repo1 = SQLiteRepository(":memory:")
    shop = seed_demo_data(repo1, normalize_fn=normalize_name)
    assert shop is not None
    zip_bytes = repo1.export_csv_zip(shop.id)
    db_bytes = repo1.export_sqlite_bytes(shop.id)

    repo2 = SQLiteRepository(":memory:")
    counts_zip = repo2.restore_from_backup_zip(zip_bytes)
    assert counts_zip["shops"] == 1
    assert counts_zip["customers"] == 5
    assert counts_zip["transactions"] == 8

    repo3 = SQLiteRepository(":memory:")
    counts_db = repo3.restore_from_sqlite_bytes(db_bytes)
    assert counts_db["transactions"] == 8
