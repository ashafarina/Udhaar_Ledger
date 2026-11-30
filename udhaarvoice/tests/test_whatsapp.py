"""Tests for WhatsApp E.164 phone normalization, statement formatting, and URL encoding."""

from __future__ import annotations

from urllib.parse import parse_qs, urlparse

from database import SQLiteRepository, hash_pin
from ledger import LedgerService
from whatsapp_service import (
    build_whatsapp_url,
    format_reminder_message,
    format_statement_message,
    normalize_phone_e164,
)


def test_e164_phone_normalization() -> None:
    assert normalize_phone_e164("+91 98765-43210") == "919876543210"
    assert normalize_phone_e164("09876543210") == "919876543210"
    assert normalize_phone_e164("9876543210") == "919876543210"
    assert normalize_phone_e164("+44 7911 123456") == "447911123456"
    assert normalize_phone_e164(None) is None
    assert normalize_phone_e164("   ") is None
    assert normalize_phone_e164("123") is None


def test_whatsapp_url_format_and_encoding() -> None:
    msg = "Namaste Suresh, Balance: ₹1,18,000 & Sugar 2kg!"
    url_with_phone = build_whatsapp_url(msg, phone="098765 43210")
    parsed = urlparse(url_with_phone)
    assert parsed.scheme == "https"
    assert parsed.netloc == "wa.me"
    assert parsed.path == "/919876543210"
    qs = parse_qs(parsed.query)
    assert qs["text"] == [msg]

    url_no_phone = build_whatsapp_url(msg, phone=None)
    parsed_no = urlparse(url_no_phone)
    assert parsed_no.path == "/"
    assert parse_qs(parsed_no.query)["text"] == [msg]


def test_statement_and_multilingual_reminder() -> None:
    repo = SQLiteRepository(":memory:")
    shop = repo.create_shop("Sri Balaji Kirana", hash_pin("1234"), language="ta")
    ledger = LedgerService(repo)
    cust = ledger.add_customer(shop.id, "Suresh", "+919876543210")
    ledger.add_credit(shop.id, cust.id, "1200", "Rice 20kg")
    ledger.record_payment(shop.id, cust.id, "200", "Cash")

    stmt = ledger.get_customer_statement(shop.id, cust.id)
    msg = format_statement_message(stmt, language="ta")
    assert "Sri Balaji Kirana" in msg
    assert "Suresh" in msg
    assert "₹1,000" in msg
    assert "₹1,200" in msg
    assert "₹200" in msg

    rem_hi = format_reminder_message(shop.name, cust.name, stmt.closing_balance_paise, language="hi")
    assert "₹1,000" in rem_hi
    assert "Suresh" in rem_hi
