"""Append-only digital udhaar ledger business logic.

All financial state changes go through LedgerService. Money is stored strictly
as integer paise; corrections append a REVERSAL entry plus an optional new entry
linked by `reverses_txn_id`.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from database import (
    Customer,
    DuplicateIdempotencyKeyError,
    LedgerRepository,
    Transaction,
    TxnSource,
    TxnType,
    now_ist_iso,
)
from utils import format_inr, normalize_name, parse_rupees_to_paise

DEFAULT_SANITY_LIMIT_PAISE = 50_000 * 100  # ₹50,000


class LedgerError(Exception):
    """Base exception for ledger validation and business rules."""


class InvalidAmountError(LedgerError):
    """Raised when an amount is non-numeric, <= 0, or malformed."""


class SanityLimitExceededError(LedgerError):
    """Raised when an amount exceeds the configured sanity limit without double-confirmation."""

    def __init__(self, amount_paise: int, limit_paise: int) -> None:
        self.amount_paise = amount_paise
        self.limit_paise = limit_paise
        super().__init__(
            f"Amount {format_inr(amount_paise)} exceeds sanity limit {format_inr(limit_paise)}. "
            "Explicit second confirmation required."
        )


class OverpaymentConfirmationRequiredError(LedgerError):
    """Raised when a payment exceeds the customer's current outstanding balance."""

    def __init__(self, payment_paise: int, balance_paise: int) -> None:
        self.payment_paise = payment_paise
        self.balance_paise = balance_paise
        super().__init__(
            f"Payment {format_inr(payment_paise)} exceeds outstanding balance "
            f"{format_inr(balance_paise)}. Extra confirmation required."
        )


class DuplicateTransactionError(LedgerError):
    """Raised when an idempotency key has already been committed."""

    def __init__(self, idempotency_key: str, existing_txn: Transaction | None = None) -> None:
        self.idempotency_key = idempotency_key
        self.existing_txn = existing_txn
        super().__init__(f"Transaction already committed for key {idempotency_key}.")


class ReversalError(LedgerError):
    """Raised when reversing an invalid or already-reversed transaction."""


class CustomerNotFoundError(LedgerError):
    """Raised when a referenced customer does not exist in the shop."""


@dataclass(frozen=True)
class StatementData:
    shop_name: str
    customer: Customer
    date_from: str | None
    date_to: str | None
    opening_balance_paise: int
    credits_paise: int
    payments_paise: int
    reversals_net_paise: int
    closing_balance_paise: int
    transactions: list[Transaction]
    reversed_ids: set[str]


class LedgerService:
    """Validated, append-only ledger operations scoped by shop_id."""

    def __init__(
        self,
        repo: LedgerRepository,
        sanity_limit_paise: int = DEFAULT_SANITY_LIMIT_PAISE,
    ) -> None:
        self.repo = repo
        self.sanity_limit_paise = sanity_limit_paise

    @staticmethod
    def _validate_amount_paise(amount: str | int | float | Decimal) -> int:
        try:
            return parse_rupees_to_paise(amount)
        except ValueError as exc:
            raise InvalidAmountError(str(exc)) from exc

    def _check_sanity_limit(self, amount_paise: int, confirm_high_amount: bool) -> None:
        if amount_paise > self.sanity_limit_paise and not confirm_high_amount:
            raise SanityLimitExceededError(amount_paise, self.sanity_limit_paise)

    @staticmethod
    def compute_balance_from_transactions(transactions: list[Transaction]) -> int:
        """Compute net outstanding balance in paise from a list of transactions.

        CREDIT adds, PAYMENT subtracts, REVERSAL negates the original CREDIT/PAYMENT
        referenced by `reverses_txn_id`.
        """
        by_id = {t.id: t for t in transactions}
        balance = 0
        for txn in transactions:
            if txn.type == "CREDIT":
                balance += txn.amount_paise
            elif txn.type == "PAYMENT":
                balance -= txn.amount_paise
            elif txn.type == "REVERSAL":
                orig = by_id.get(txn.reverses_txn_id or "")
                if orig is not None:
                    if orig.type == "CREDIT":
                        balance -= txn.amount_paise
                    elif orig.type == "PAYMENT":
                        balance += txn.amount_paise
        return balance

    def get_customer_balance_paise(self, shop_id: str, customer_id: str) -> int:
        txns = self.repo.list_transactions(shop_id, customer_id=customer_id)
        return self.compute_balance_from_transactions(txns)

    def get_all_customer_balances(self, shop_id: str) -> dict[str, int]:
        customers = self.repo.list_customers(shop_id)
        txns = self.repo.list_transactions(shop_id)
        grouped: dict[str, list[Transaction]] = {c.id: [] for c in customers}
        for t in txns:
            grouped.setdefault(t.customer_id, []).append(t)
        return {cid: self.compute_balance_from_transactions(ct) for cid, ct in grouped.items()}

    def add_customer(self, shop_id: str, name: str, phone: str | None = None) -> Customer:
        clean_name = (name or "").strip()
        if not clean_name:
            raise LedgerError("Customer name cannot be empty.")
        return self.repo.create_customer(
            shop_id=shop_id,
            name=clean_name,
            name_normalized=normalize_name(clean_name),
            phone=phone,
        )

    def update_customer(
        self,
        shop_id: str,
        customer_id: str,
        name: str,
        phone: str | None = None,
    ) -> Customer:
        clean_name = (name or "").strip()
        if not clean_name:
            raise LedgerError("Customer name cannot be empty.")
        return self.repo.update_customer(
            shop_id=shop_id,
            customer_id=customer_id,
            name=clean_name,
            name_normalized=normalize_name(clean_name),
            phone=phone if phone is not None else "",
        )

    def _insert_or_raise_duplicate(self, txn: Transaction) -> Transaction:
        try:
            return self.repo.insert_transaction(txn)
        except DuplicateIdempotencyKeyError as exc:
            raise DuplicateTransactionError(exc.idempotency_key, exc.existing_txn) from exc

    def add_credit(
        self,
        shop_id: str,
        customer_id: str,
        amount: str | int | float | Decimal,
        description: str = "",
        idempotency_key: str | None = None,
        source: TxnSource = "MANUAL",
        raw_transcript: str | None = None,
        confirm_high_amount: bool = False,
    ) -> Transaction:
        cust = self.repo.get_customer(shop_id, customer_id)
        if not cust:
            raise CustomerNotFoundError(f"Customer not found: {customer_id}")
        amount_paise = self._validate_amount_paise(amount)
        self._check_sanity_limit(amount_paise, confirm_high_amount)

        key = idempotency_key or f"cred_{uuid.uuid4().hex}"
        txn = Transaction(
            id=f"txn_{uuid.uuid4().hex[:12]}",
            shop_id=shop_id,
            customer_id=customer_id,
            type="CREDIT",
            amount_paise=amount_paise,
            description=(description or "").strip(),
            created_at=now_ist_iso(),
            reverses_txn_id=None,
            idempotency_key=key,
            source=source,
            raw_transcript=raw_transcript,
        )
        return self._insert_or_raise_duplicate(txn)

    def record_payment(
        self,
        shop_id: str,
        customer_id: str,
        amount: str | int | float | Decimal,
        description: str = "",
        idempotency_key: str | None = None,
        source: TxnSource = "MANUAL",
        raw_transcript: str | None = None,
        confirm_high_amount: bool = False,
        confirm_overpayment: bool = False,
    ) -> Transaction:
        cust = self.repo.get_customer(shop_id, customer_id)
        if not cust:
            raise CustomerNotFoundError(f"Customer not found: {customer_id}")
        amount_paise = self._validate_amount_paise(amount)
        self._check_sanity_limit(amount_paise, confirm_high_amount)

        current_balance = self.get_customer_balance_paise(shop_id, customer_id)
        if amount_paise > current_balance and not confirm_overpayment:
            raise OverpaymentConfirmationRequiredError(amount_paise, current_balance)

        key = idempotency_key or f"pay_{uuid.uuid4().hex}"
        txn = Transaction(
            id=f"txn_{uuid.uuid4().hex[:12]}",
            shop_id=shop_id,
            customer_id=customer_id,
            type="PAYMENT",
            amount_paise=amount_paise,
            description=(description or "").strip(),
            created_at=now_ist_iso(),
            reverses_txn_id=None,
            idempotency_key=key,
            source=source,
            raw_transcript=raw_transcript,
        )
        return self._insert_or_raise_duplicate(txn)

    def reverse_and_correct(
        self,
        shop_id: str,
        original_txn_id: str,
        idempotency_key: str | None = None,
        new_amount: str | int | float | Decimal | None = None,
        new_type: TxnType | None = None,
        new_description: str | None = None,
        new_customer_id: str | None = None,
        reason: str = "Correction",
        source: TxnSource = "MANUAL",
        raw_transcript: str | None = None,
        confirm_high_amount: bool = False,
        confirm_overpayment: bool = False,
    ) -> tuple[Transaction, Transaction | None]:
        """Append a REVERSAL entry (and optional replacement entry) linked by reverses_txn_id."""
        orig = self.repo.get_transaction(shop_id, original_txn_id)
        if not orig:
            raise ReversalError(f"Transaction not found: {original_txn_id}")
        if orig.type == "REVERSAL":
            raise ReversalError("Cannot reverse a REVERSAL transaction.")
        reversed_ids = self.repo.get_reversed_txn_ids(shop_id)
        if orig.id in reversed_ids:
            raise ReversalError(f"Transaction {orig.id} has already been reversed.")

        base_key = idempotency_key or f"rev_{uuid.uuid4().hex}"
        rev_key = f"{base_key}_rev"

        # Validate replacement before inserting the reversal so partial failure doesn't happen
        replacement_paise: int | None = None
        target_type: TxnType = new_type or orig.type
        target_customer_id = new_customer_id or orig.customer_id
        if new_amount is not None:
            if target_type not in ("CREDIT", "PAYMENT"):
                raise ReversalError("Replacement transaction must be CREDIT or PAYMENT.")
            cust = self.repo.get_customer(shop_id, target_customer_id)
            if not cust:
                raise CustomerNotFoundError(f"Customer not found: {target_customer_id}")
            replacement_paise = self._validate_amount_paise(new_amount)
            self._check_sanity_limit(replacement_paise, confirm_high_amount)
            if target_type == "PAYMENT":
                # Calculate balance after reversing orig
                cur_balance = self.get_customer_balance_paise(shop_id, target_customer_id)
                if target_customer_id == orig.customer_id:
                    projected_after_rev = cur_balance + (
                        -orig.amount_paise if orig.type == "CREDIT" else orig.amount_paise
                    )
                else:
                    projected_after_rev = cur_balance
                if replacement_paise > projected_after_rev and not confirm_overpayment:
                    raise OverpaymentConfirmationRequiredError(
                        replacement_paise, projected_after_rev
                    )

        reversal_txn = Transaction(
            id=f"txn_{uuid.uuid4().hex[:12]}",
            shop_id=shop_id,
            customer_id=orig.customer_id,
            type="REVERSAL",
            amount_paise=orig.amount_paise,
            description=f"Reversal ({reason}): {orig.description}".strip(": "),
            created_at=now_ist_iso(),
            reverses_txn_id=orig.id,
            idempotency_key=rev_key,
            source=source,
            raw_transcript=raw_transcript,
        )
        saved_rev = self._insert_or_raise_duplicate(reversal_txn)

        saved_new: Transaction | None = None
        if replacement_paise is not None:
            desc = new_description if new_description is not None else orig.description
            new_txn = Transaction(
                id=f"txn_{uuid.uuid4().hex[:12]}",
                shop_id=shop_id,
                customer_id=target_customer_id,
                type=target_type,
                amount_paise=replacement_paise,
                description=(desc or "").strip(),
                created_at=now_ist_iso(),
                reverses_txn_id=orig.id,
                idempotency_key=f"{base_key}_new",
                source=source,
                raw_transcript=raw_transcript,
            )
            saved_new = self._insert_or_raise_duplicate(new_txn)

        return saved_rev, saved_new

    def get_dashboard_summary(self, shop_id: str) -> dict[str, Any]:
        today_str = now_ist_iso()[:10]
        customers = self.repo.list_customers(shop_id)
        cust_map = {c.id: c for c in customers}
        txns = self.repo.list_transactions(shop_id)
        reversed_ids = self.repo.get_reversed_txn_ids(shop_id)
        balances = self.get_all_customer_balances(shop_id)

        total_outstanding = sum(b for b in balances.values() if b > 0)
        credit_today = sum(
            t.amount_paise
            for t in txns
            if t.created_at[:10] == today_str and t.type == "CREDIT" and t.id not in reversed_ids
        )
        payments_today = sum(
            t.amount_paise
            for t in txns
            if t.created_at[:10] == today_str and t.type == "PAYMENT" and t.id not in reversed_ids
        )

        top_outstanding = sorted(
            [
                {"customer": cust_map[cid], "balance_paise": bal}
                for cid, bal in balances.items()
                if bal > 0 and cid in cust_map
            ],
            key=lambda item: -item["balance_paise"],
        )

        recent = list(reversed(txns[-10:]))
        recent_enriched = [
            {
                "txn": t,
                "customer_name": cust_map[t.customer_id].name if t.customer_id in cust_map else "Unknown",
                "is_reversed": t.id in reversed_ids,
            }
            for t in recent
        ]

        return {
            "total_outstanding_paise": total_outstanding,
            "credit_today_paise": credit_today,
            "payments_today_paise": payments_today,
            "customer_count": len(customers),
            "top_outstanding": top_outstanding,
            "recent_transactions": recent_enriched,
            "balances": balances,
        }

    def get_customer_statement(
        self,
        shop_id: str,
        customer_id: str,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> StatementData:
        shop = self.repo.get_shop(shop_id)
        customer = self.repo.get_customer(shop_id, customer_id)
        if not customer:
            raise CustomerNotFoundError(f"Customer not found: {customer_id}")

        all_txns = self.repo.list_transactions(shop_id, customer_id=customer_id)
        reversed_ids = self.repo.get_reversed_txn_ids(shop_id)
        by_id = {t.id: t for t in all_txns}

        opening_txns: list[Transaction] = []
        period_txns: list[Transaction] = []
        for t in all_txns:
            d = t.created_at[:10]
            if date_from and d < date_from[:10]:
                opening_txns.append(t)
            elif date_to and d > date_to[:10]:
                continue
            else:
                period_txns.append(t)

        opening_balance = self.compute_balance_from_transactions(opening_txns)
        credits_paise = sum(t.amount_paise for t in period_txns if t.type == "CREDIT")
        payments_paise = sum(t.amount_paise for t in period_txns if t.type == "PAYMENT")

        reversals_net = 0
        for t in period_txns:
            if t.type == "REVERSAL":
                orig = by_id.get(t.reverses_txn_id or "")
                if orig and orig.type == "CREDIT":
                    reversals_net -= t.amount_paise
                elif orig and orig.type == "PAYMENT":
                    reversals_net += t.amount_paise

        closing_balance = opening_balance + credits_paise - payments_paise + reversals_net
        return StatementData(
            shop_name=shop.name if shop else "Kirana Store",
            customer=customer,
            date_from=date_from,
            date_to=date_to,
            opening_balance_paise=opening_balance,
            credits_paise=credits_paise,
            payments_paise=payments_paise,
            reversals_net_paise=reversals_net,
            closing_balance_paise=closing_balance,
            transactions=period_txns,
            reversed_ids=reversed_ids,
        )
